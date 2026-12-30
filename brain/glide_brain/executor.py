"""Low-latency desktop action execution, adaptive settle detection, and drag physics.

Extracted from `realtime.py` to separate physical UI actuation & screen-change
verification from session transport and turn orchestration. Uses zero regexes.
"""

from __future__ import annotations

import asyncio
import base64
import math
import time

from . import code_brain, places
from .agent import describe
from .hands import Hands
from .text_utils import is_masked_password, normalize_key
from .zoom import make_zoom


class ActionExecutorMixin:
    """Mixin providing fast, verified desktop actuation for `RealtimeFront`."""

    def _win_rect(self) -> list[float] | None:
        f = self.obs.get("frame") or []
        return f if len(f) == 4 and f[2] > 80 and f[3] > 60 else None

    def _point(self, a: dict) -> dict:
        """Convert screenshot pixels to screen points."""
        s = self.shot
        if not s or "x" not in a or "y" not in a:
            return a
        k = s["pt_per_px"]
        return {**a, "x": s["origin_x"] + float(a["x"]) * k, "y": s["origin_y"] + float(a["y"]) * k}

    def _told_at(self, act: dict) -> str:
        if self.shot and places.scaled(self.precise.spec):
            return f"{act['x'] * 1000 / self.shot['width']:.0f}, {act['y'] * 1000 / self.shot['height']:.0f}"
        return f"{act['x']}, {act['y']}"

    async def _grid(self, cols: int = 96, rect: list[float] | None = None) -> bytes | None:
        try:
            r = await asyncio.wait_for(
                self.hands.call("/grid", {"cols": cols, **({"rect": rect} if rect else {})}),
                2.0,
            )
            return base64.b64decode(r["grid"]) if r.get("grid") else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _moved(a: bytes | None, b: bytes | None, level: int = 10) -> int:
        if not a or not b or len(a) != len(b):
            return -1 if not a or not b else len(b)
        return sum(1 for x, y in zip(a, b) if abs(x - y) > level)

    async def _patch(self, at: dict) -> bytes | None:
        return await self._grid(24, [at["x"] - 24, at["y"] - 14, 48, 28])

    async def _spot(self, at: list[float], size: int) -> bytes | None:
        return await self._grid(size // 2, [round(at[0]) - size // 2, round(at[1]) - size // 2, size, size])

    async def _look_of(self, at: list[float]) -> tuple[bytes, int] | None:
        got = None
        for size in (24, 48, 80):
            g = await self._spot(at, size)
            if g:
                got = (g, size)
                if max(g) - min(g) > 40:
                    break
        return got

    def _slight(self, a: bytes | None, b: bytes | None) -> bool:
        return self._moved(a, b, 24) <= 80 and self._moved(a, b) <= 250

    def _elsewhere(self, a: bytes | None, b: bytes | None, rect: list[float] | None) -> bool:
        if not a or not b or len(a) != len(b) or not rect or not self.last_point:
            return False
        cell, (px, py) = rect[2] / 240, self.last_point[:2]
        moved = [i for i, (x, y) in enumerate(zip(a, b)) if abs(x - y) > 10]
        return self._slight(a, b) and all(
            abs(rect[0] + (i % 240 + 0.5) * cell - px) > 40 or abs(rect[1] + (i // 240 + 0.5) * cell - py) > 40
            for i in moved
        )

    async def _settle(self, max_s: float, close: bool = False) -> bytes | None:
        """Wait briefly until screen motion settles, returning the latest grid snapshot."""
        look = (lambda: self._grid(240, self._win_rect())) if close else self._grid
        still = 2 if close else 6
        t0 = time.perf_counter()
        await asyncio.sleep(0.04)
        prev = await look()
        while time.perf_counter() - t0 < max_s:
            await asyncio.sleep(0.04)
            cur = await look()
            if cur is None or 0 <= self._moved(prev, cur) <= still:
                return cur if close else None
            prev = cur
        return prev if close else None

    async def _late(self, before: bytes, rect: list[float] | None, pointed: bool) -> tuple[bool, bytes | None]:
        """Short bounded wait when an action has not visually settled yet.
        Returns `(meaningful_change, latest_grid)` so `_effect` reuses the captured grid."""
        now = await self._grid(240, rect)
        due = self.lag
        same = self._moved(before, now) == 0 or (pointed and self._elsewhere(before, now, rect))
        max_wait = 0.20 if self.continuous else 0.70
        base_wait = (0.15 if self.continuous else 0.35) if same else 0.0
        wait = min(max_wait, max(base_wait, due * 1.1))
        if not now or not wait or (self.stirs and not same):
            return True, now
        while (after := time.perf_counter() - self.t_last_act) < wait:
            await asyncio.sleep(0.04)
            cur = await self._grid(240, rect)
            if self._slight(now, cur):
                continue
            if after >= due * 0.6:
                if after > 0.3:
                    self.lag = min(0.8, after)
                settled = await self._settle(0.35, close=True)
                latest = settled or await self._grid(240, rect)
                return (not self._slight(before, latest)), latest
            now = cur
        latest = await self._grid(240, rect)
        if self._slight(before, latest):
            return False, latest
        if not same:
            self.lag = due / 2 if due > 0.4 else 0.0
        return True, latest

    async def _effect(
        self,
        op: dict,
        r: dict,
        before: bytes | None,
        rect: list[float] | None,
        after: bytes | None = None,
    ) -> tuple[str, bool]:
        if op.get("op") == "type":
            want, now = op.get("text", ""), r.get("value")
            if now is None and not op.get("enter"):
                return "已输入（读不到这里的内容，看画面确认）", False
            if want and op.get("enter") and now is not None and not now.strip():
                return "已输入并按了回车，但按回车前输入框里读不到这些字，看画面确认有没有进去，不要直接重发", False
            if not want or op.get("enter"):
                return "已输入", False
            if is_masked_password(now, want):
                return f"已输入，这里只显示圆点，现在有 {len(now)} 个字符（输入了 {len(want)} 个）", False
            flat_want = "".join(want.split())
            flat_now = "".join(now.split())
            if flat_want[:60] in flat_now or (flat_now[:60] and flat_now[:60] in flat_want):
                return f"已输入，输入框现在是「{now[:60]}」", False
            return f"没有输入进去：输入框现在是「{now[:60]}」", True
        if before is None:
            return "成功", False
        cur = after if after is not None else await self._grid(240, rect)
        n = self._moved(before, cur)
        if n == 0:
            if op.get("op") == "scroll":
                return "没有滚动：画面没有任何变化。可能已经到头，或者要用 id/what 指明在哪个列表里滚", True
            if op.get("op") == "key":
                return "已按，画面没有变化", False
            if op.get("op") == "release":
                return "已松手", False
            return "已执行，但画面没有任何变化：可能它本来就是这个状态，也可能没点中或点了没有作用", True
        return "成功，画面有变化", False

    def _landing(self, op: dict) -> list[float] | None:
        if op.get("op") == "drag" and op.get("path"):
            return op["path"][-1]
        if op.get("op") in ("click", "double", "right", "press", "scroll", "type"):
            if op.get("x") is not None and op.get("y") is not None:
                return [float(op["x"]), float(op["y"])]
            if op.get("id") is not None:
                e = next((e for e in self.obs.get("elements", []) if e.get("id") == op["id"]), None)
                if e:
                    return [float(e["x"]), float(e["y"])]
        return self.last_point

    def _carry(self, now: list[float], to: list[float]) -> list[float]:
        h = self.held
        p1, seen, gain = h["at"], h.get("seen"), [None, None]
        if seen:
            for i in (0, 1):
                dp, dq = p1[i] - seen[0][i], now[i] - seen[1][i]
                if abs(dp) > 12 and 0.25 < dq / dp < 5:
                    gain[i] = dq / dp
        gain = [g or next((o for o in gain if o), None) or k for g, k in zip(gain, self.gain)]
        h["seen"], self.gain = (list(p1), list(now)), gain
        aim = [p1[i] + (to[i] - now[i]) / gain[i] for i in (0, 1)]
        self.log(f"realtime: carry gain {gain[0]:.2f},{gain[1]:.2f}")
        f = self._win_rect()
        return [min(max(v, f[i] + 2), f[i] + f[i + 2] - 2) for i, v in enumerate(aim)] if f else aim

    async def _followed(self, start: list[float], end: list[float], look: tuple[bytes, int, bytes | None, bytes | None] | None) -> bool:
        if not look or max(abs(end[0] - start[0]), abs(end[1] - start[1])) < 24:
            return True
        await asyncio.sleep(0.04)
        was, size, blank, start_look = look
        if start_look and max(start_look) - min(start_look) <= 12:
            here = await self._spot(start, 24)
            if here and self._moved(start_look, here, 16) < len(here) * 0.35:
                self.log("realtime: drag check: nothing was picked up")
                return True
        n, slack = size // 2, 6
        m = n + 2 * slack
        there = await self._spot(end, size + 4 * slack)
        if not there or not blank or not len(was) == len(blank) == n * n or len(there) != m * m:
            return True

        def differs(a: bytes, dx: int, dy: int) -> float:
            return sum(
                1
                for r in range(n)
                for x, y in zip(a[r * n : (r + 1) * n], there[(r + dy) * m + dx : (r + dy) * m + dx + n])
                if abs(x - y) > 16
            ) / (n * n)

        off = min(differs(was, dx, dy) for dy in range(2 * slack + 1) for dx in range(2 * slack + 1))
        came = differs(blank, slack, slack)
        self.log(f"realtime: drag check: {off:.0%} unlike picked, {came:.0%} unlike before")
        return off < 0.35 and came > off + 0.2

    def _strokes(self, a: dict) -> tuple[list[list[list[float]]], str]:
        s = self.shot or {}
        if not s.get("pt_per_px"):
            return [], "还没有截图"
        k = s["pt_per_px"]
        f = self.obs.get("frame") or []
        safe = None
        if len(f) == 4:
            safe = (
                (f[0] - s["origin_x"]) / k + 8,
                (f[1] - s["origin_y"]) / k + 50,
                (f[0] + f[2] - s["origin_x"]) / k - 8,
                (f[1] + f[3] - s["origin_y"]) / k - 55,
            )
        paths = []
        for n, st in enumerate((a.get("strokes") or [])[:3], 1):
            try:
                if st.get("ellipse"):
                    cx, cy, rx, ry = (float(v) for v in st["ellipse"][:4])
                    a0, a1 = (float(v) for v in (st.get("arc") or [0, 360])[:2])
                    if a1 <= a0:
                        a1 += 360
                    m = max(12, int((a1 - a0) / 6))
                    px = [
                        (
                            cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / m)),
                            cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / m)),
                        )
                        for i in range(m + 1)
                    ]
                elif st.get("points"):
                    px = [(float(p[0]), float(p[1])) for p in st["points"] if isinstance(p, (list, tuple)) and len(p) >= 2]
                    if st.get("closed") and len(px) > 2:
                        px.append(px[0])
                else:
                    continue
            except (TypeError, ValueError):
                return [], f"第 {n} 笔参数不对"
            if len(px) < 2:
                continue
            if safe and not all(safe[0] <= x <= safe[2] and safe[1] <= y <= safe[3] for x, y in px):
                kx, ky = (1000 / s["width"], 1000 / s["height"]) if places.scaled(self.precise.spec) else (1, 1)
                return [], (
                    f"第 {n} 笔超出了画布（最前面窗口的可画范围约 x {safe[0] * kx:.0f}~{safe[2] * kx:.0f}、"
                    f"y {safe[1] * ky:.0f}~{safe[3] * ky:.0f}，还要避开工具条），这次一笔都没画，缩小或移动后再画"
                )
            paths.append([[round(s["origin_x"] + x * k, 1), round(s["origin_y"] + y * k, 1)] for x, y in px])
        return paths, "" if paths else "没有可画的笔画"

    def _risky(self, op: dict, flagged: bool = False) -> str | None:
        """Trust the planner's structured `irreversible` flag rather than regexing user prose."""
        if not flagged:
            return None
        name = op.get("name_hint") or ""
        if op.get("op") in ("press", "click", "double", "right") and op.get("id") is not None and not name:
            name = next((e.get("name") or "" for e in self.obs.get("elements", []) if e["id"] == op["id"]), "")
        t = op.get("text", "")
        if op.get("op") == "type":
            return f"提交「{t[:12]}{'…' if len(t) > 12 else ''}」"
        return f"执行「{name[:12] or op.get('combo') or '这一步'}」（无法撤回）"

    async def _perform(self, op: dict, irreversible: bool = False) -> tuple[bool, str, bool]:
        """Run one desktop action with minimal latency and screen-change verification."""
        gate = getattr(self, "_audio_gate", None)
        if gate is not None and not gate.is_set():
            await gate.wait()
        if getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False):
            return False, "已停止", False
        if op["op"] in ("type", "key") and self.work_pid:
            op["expect_pid"] = self.work_pid
        label = describe(op, self.obs)
        risky = self._risky(op, irreversible) if op["op"] not in ("hover", "select", "scroll", "mark") else None
        confirm_s = float(self.rt.get("confirm_s", 1.2))
        if risky:
            self.did_risky = True
            if confirm_s > 0:
                self.log(f"realtime: pausing {confirm_s:.1f}s before {risky}")
                await self.hands.status("acting", f"即将{risky} · Esc 取消", self.steps + [label])
                await asyncio.sleep(confirm_s)
                if getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False):
                    return False, "已停止", False
        # Always display the actual accepted action label — never stale overheard ASR caption text!
        await self.hands.status("acting", label, self.steps + [label])
        if not self.t_first_action:
            self.t_first_action = time.perf_counter()
            self.log(f"realtime: first action {(self.t_first_action - self.t_stop) * 1000:.0f} ms after speech end")
        rect = self._win_rect()
        need_grid = op["op"] in ("click", "press", "double", "right", "scroll", "drag")
        before = await self._grid(240, rect) if need_grid else None
        grabbing = op["op"] == "drag" and op.get("hold") and not self.held
        look = await self._look_of(op["path"][0]) if grabbing else None
        if look:
            look = (*look, await self._spot(op["path"][-1], look[1]), await self._spot(op["path"][0], 24))
        r = await self.hands.act({k: v for k, v in op.items() if k != "name_hint"})
        if grabbing and r.get("held"):
            start, end = op["path"][0], op["path"][-1]
            if await self._followed(start, end, look):
                await self.hands.act({"op": "release"})
            else:
                self.held = {"at": list(end)}
        elif self.held and r.get("held"):
            self.held["at"] = list(op["path"][-1])
        else:
            self.held = None
        self.t_last_act = time.perf_counter()
        self.last_point = self._landing(op)
        ok = bool(r.get("ok"))
        if ok and op["op"] == "open" and r.get("pid"):
            self.work_pid = int(r["pid"])
        elif ok and op["op"] in ("press", "click", "double", "right"):
            await self._follow_front()
        self.steps.append(label + ("" if ok else f"（失败：{r.get('error')}）"))
        if not ok:
            self.notes.append(f"{label}：失败，{r.get('error')}")
            return False, f"失败：{r.get('error')}", False
        settled: bytes | None = None
        if op["op"] == "open" or op.get("enter") or op.get("combo") in ("return", "enter"):
            settled = await self._settle(0.18 if self.continuous else 0.35)
        elif op["op"] == "scroll":
            settled = await self._settle(0.20 if self.continuous else 0.35, close=True)
        elif op["op"] not in ("type", "mark", "capture_window", "key"):
            settled = await self._settle(0.10 if self.continuous else 0.18)
        self.faint = False
        after_grid = settled
        if before and op["op"] in ("click", "press", "double", "right", "scroll"):
            pointed = op["op"] != "scroll"
            changed, after_grid = await self._late(before, rect, pointed)
            self.faint = (not changed) and pointed
        note, dead = await self._effect(op, r, before, rect, after=after_grid)
        self.faint = self.faint and not dead
        if self.faint:
            note = "画面只有很小的变化，可能只是鼠标停在上面的样子，看清楚有没有真的生效"
        if self.held:
            note, dead = (
                "还按着没松手：拖着的东西没有跟到指针（红十字）这里。看清它现在在哪，用 "
                '{"type": "carry", "now": [它现在的中心 x, y], "to": [要它到的中心 x, y]} 继续带着走，可以多次；'
                '已经到位就 {"type": "release"} 松手',
                False,
            )
        self.notes.append(f"{label}：{note}")
        self.no_use = label if dead else ""
        return True, note, dead

    async def _drive_act(self, act: dict) -> tuple[str, str, bool]:
        """Dispatch one structured driver action and return `(label, note, had_no_effect)`."""
        if act.get("type") == "drag" and self.held and len(act.get("path") or []) > 1:
            act = {"type": "carry", "now": act["path"][0], "to": act["path"][-1]}
        kind, eid = act.get("type"), act.get("id")
        at = self._point({"x": act["x"], "y": act["y"]}) if eid is None and act.get("x") is not None and act.get("y") is not None else {}
        tgt = {"id": eid} if eid is not None else at
        if kind == "wait":
            wait_s = min(5000, int(act.get("ms") or 500)) / 1000.0
            end_t = time.perf_counter() + wait_s
            while time.perf_counter() < end_t:
                if getattr(self, "_audio_stopped", False) or getattr(self, "_audio_redirect", False):
                    return "等待", "收到停止/新语音，已中断等待", False
                if self.audio_feed:
                    ev_res = await self._poll_audio()
                    if ev_res == "stop":
                        return "等待", "收到停止语音，已中断等待", False
                    if ev_res == "redirect":
                        self._audio_redirect = True
                        return "等待", "收到新语音，立刻继续", False
                await asyncio.sleep(min(0.10, max(0.01, end_t - time.perf_counter())))
            return "等待", "等了一下", False
        if kind == "zoom":
            rect = act.get("rect")
            if not isinstance(rect, list) or len(rect) != 4:
                return "放大", "需要 rect=[left, top, width, height]", True
            try:
                import cv2
                import numpy as np

                rgb = None
                ring = getattr(self.hands, "ring", None)
                bf = ring.latest() if ring is not None else None
                if bf is not None:
                    rgb = bf.rgb
                    s = self.shot or {}
                    k = float(s.get("pt_per_px") or 1.0)
                    ox, oy = float(s.get("origin_x") or 0.0), float(s.get("origin_y") or 0.0)
                    rect_native = [ox + float(rect[0]) * k, oy + float(rect[1]) * k, float(rect[2]) * k, float(rect[3]) * k]
                elif self.shot and self.shot.get("image"):
                    arr = cv2.imdecode(np.frombuffer(base64.b64decode(self.shot["image"]), np.uint8), cv2.IMREAD_COLOR)
                    if arr is not None:
                        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    rect_native = [float(v) for v in rect]
                if rgb is None:
                    return "放大", "当前没有可用图像", True
                self.zoom_region = make_zoom(rgb, rect_native)
                return f"放大 {rect}", "已截取局部放大图并附带全屏坐标刻度，请看放大图再操作", False
            except Exception as exc:
                return "放大", f"失败：{exc}", True
        if kind == "recall":
            q = str(act.get("query") or "all_speech").strip()
            res = self.history_store.recall(q, max_frames=3)
            self.recall_context = (res.format_text(), res.images)
            return f"回看 {q[:30]}", f"已检索到 {len(res.lines)} 条记录与 {len(res.images)} 张历史截图", False
        if kind == "solve":
            if not self.system2_cfg.get("allow_solve", True):
                return "求解", "当前未启用 solve", True
            try:
                out = await code_brain.run_solve_async(str(act.get("code") or ""), timeout_s=3.0)
                return "纯计算求解", f"输出：\n{out}", False
            except Exception as exc:
                return "纯计算求解", f"出错：{exc}", True
        if kind == "shell":
            if not self.system2_cfg.get("allow_shell", False):
                return "shell", "当前模式未启用 shell，请改用界面操作或 solve", True
            cmd = str(act.get("cmd") or "").strip()
            if hasattr(self.hands, "run_shell"):
                res = await self.hands.run_shell(cmd)
            else:
                res = await code_brain.run_shell(cmd)
            self.steps.append(f"执行命令 {cmd[:32]}")
            return f"shell {cmd[:40]}", f"exit={res['exit_code']}:\n{res['output'][:1500]}", not res["ok"]
        if kind == "draw":
            paths, why = self._strokes({"strokes": act.get("strokes") or []})
            if not paths:
                return "画", "没画：" + why, True
            blank = False
            for path in paths:
                r = await self.hands.act({"op": "drag", "path": path, "check": True})
                self.last_point = path[-1]
                blank = blank or r.get("marked") is False
            self.steps.append(f"画 {len(paths)} 笔")
            return f"画 {len(paths)} 笔", "没有留下痕迹，这里现在不能画" if blank else "画上了", blank
        if kind == "click":
            if not tgt:
                return "点击", "没说点哪里", True
            op = (
                {"op": "right" if act.get("right") else "press" if not act.get("double") else "double", **tgt}
                if eid is not None
                else {
                    "op": "right" if act.get("right") else "double" if act.get("double") else "click",
                    **tgt,
                    "name_hint": f"位置 ({self._told_at(act)})",
                }
            )
        elif kind == "type":
            op = {
                "op": "type",
                "text": str(act.get("text") or ""),
                "enter": bool(act.get("enter")),
                "replace": bool(act.get("replace")),
                "keys": bool(act.get("keystrokes")),
                **({"id": eid} if eid is not None else {}),
            }
            if at:
                await self.hands.act({"op": "click", **at})
        elif kind == "key":
            combo = str(act.get("combo") or "").strip()
            if not combo:
                return "按键", "缺少快捷键 combo，未执行", True
            op = {"op": "key", "combo": combo, "times": max(1, min(100, int(act.get("times") or 1)))}
        elif kind == "scroll":
            op = {"op": "scroll", "dy": max(-300, min(300, int(act.get("dy") or -5))), **tgt}
        elif kind == "drag":
            pts = [self._point({"x": q[0], "y": q[1]}) for q in act.get("path") or [] if len(q) >= 2]
            if len(pts) < 2:
                return "拖动", "至少要两个点", True
            default_hold = isinstance(self.hands, Hands)
            op = {"op": "drag", "path": [[q["x"], q["y"]] for q in pts], "step_us": 3000, "hold": bool(act.get("hold", default_hold))}
        elif kind == "carry":
            if not self.held:
                return "带着走", "现在没有按住东西，用 drag", True
            now, to = act.get("now") or [], act.get("to") or []
            if len(now) < 2 or len(to) < 2:
                return "带着走", "要给 now 和 to", True
            now, to = (self._point({"x": q[0], "y": q[1]}) for q in (now, to))
            op = {"op": "drag", "path": [self._carry([now["x"], now["y"]], [to["x"], to["y"]])], "step_us": 3000, "hold": True}
        elif kind == "release":
            op = {"op": "release"}
        elif kind == "select":
            op = {"op": "select", "id": eid, **({"to_id": act["to_id"]} if act.get("to_id") is not None else {})}
        elif kind == "hover":
            op = {"op": "hover", **tgt}
        elif kind == "open":
            app_name = str(act.get("app") or "").strip()
            if not app_name:
                return "打开", "缺少 App 名称，未执行", True
            if self.installed and app_name not in self.installed:
                norm = normalize_key(app_name)
                hit = next((n for n in self.installed if normalize_key(n) == norm), None)
                if hit:
                    app_name = hit
            front_now = str(self.obs.get("app") or "").strip()
            if front_now and front_now.lower() == app_name.lower() and self.obs.get("window"):
                return f"打开 {app_name}", "已在前台，无需重开", False
            op = {"op": "open", "app": app_name}
        elif kind == "point":
            op = {"op": "mark", "text": str(act.get("text") or "")[:20], "ttl": 7.0, **tgt}
        elif kind == "copy_window":
            op = {"op": "capture_window", "app": str(act.get("app") or "")}
        else:
            return str(kind), "没有这种动作", True
        ok, note, dead = await self._perform(op, bool(act.get("irreversible")))
        return describe(op, self.obs), note, dead or not ok
