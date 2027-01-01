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
from .semantic_gate import _strict_bool
from .text_utils import editable_element_ids, editable_element_values, is_masked_password, is_submit_combo, normalize_key
from .zoom import make_zoom


class ActionExecutorMixin:
    """Mixin providing fast, verified desktop actuation for `RealtimeFront`."""

    def _win_rect(self) -> list[float] | None:
        f = self.obs.get("frame") or []
        return f if len(f) == 4 and f[2] > 80 and f[3] > 60 else None

    def _point(self, a: dict) -> dict:
        """Convert screenshot pixels to screen points, keeping right/bottom endpoints inside half-open display bounds."""
        s = self.shot
        if not s or "x" not in a or "y" not in a:
            return a
        k = float(s["pt_per_px"])
        ox = float(s["origin_x"])
        oy = float(s["origin_y"])
        px = ox + float(a["x"]) * k
        py = oy + float(a["y"]) * k
        w_pt = float(s["width"]) * k if s.get("width") else 0.0
        h_pt = float(s["height"]) * k if s.get("height") else 0.0
        if s.get("disp_origin_x") is not None and s.get("display_w"):
            d_ox = float(s["disp_origin_x"])
            d_w = float(s["display_w"])
            px = max(d_ox, min(d_ox + max(0.0, d_w - 0.5), px))
        elif w_pt > 0 and ox + w_pt - 0.5 < px <= ox + w_pt + 0.5:
            px = ox + max(0.0, w_pt - 0.5)
        elif s.get("display_w") and w_pt > 0 and abs(w_pt - float(s["display_w"])) < 2.0:
            px = max(ox, min(ox + max(0.0, w_pt - 0.5), px))
        if s.get("disp_origin_y") is not None and s.get("display_h"):
            d_oy = float(s["disp_origin_y"])
            d_h = float(s["display_h"])
            py = max(d_oy, min(d_oy + max(0.0, d_h - 0.5), py))
        elif h_pt > 0 and oy + h_pt - 0.5 < py <= oy + h_pt + 0.5:
            py = oy + max(0.0, h_pt - 0.5)
        elif s.get("display_h") and h_pt > 0 and abs(h_pt - float(s["display_h"])) < 2.0:
            py = max(oy, min(oy + max(0.0, h_pt - 0.5), py))
        return {**a, "x": px, "y": py}

    def _told_at(self, act: dict) -> str:
        if self.shot and places.scaled(self.precise.spec):
            return f"{act['x'] * 1000 / self.shot['width']:.0f}, {act['y'] * 1000 / self.shot['height']:.0f}"
        return f"{act['x']}, {act['y']}"

    async def _grid_with_meta(
        self, cols: int = 96, rect: list[float] | None = None
    ) -> tuple[bytes, int, int, tuple[float, float, float, float] | None] | None:
        try:
            r = await asyncio.wait_for(
                self.hands.call("/grid", {"cols": cols, **({"rect": rect} if rect else {})}),
                2.0,
            )
            if not r.get("grid"):
                return None
            raw = base64.b64decode(r["grid"])
            g_cols = int(r.get("cols") or r.get("w") or cols)
            g_rows = int(r.get("rows") or r.get("h") or 0)
            area: tuple[float, float, float, float] | None = None
            if all(r.get(k) is not None for k in ("x", "y", "area_w", "area_h")):
                area = (float(r["x"]), float(r["y"]), float(r["area_w"]), float(r["area_h"]))
            return raw, g_cols, g_rows, area
        except Exception:  # noqa: BLE001
            return None

    async def _grid_with_dims(self, cols: int = 96, rect: list[float] | None = None) -> tuple[bytes, int, int] | None:
        res = await self._grid_with_meta(cols, rect)
        return (res[0], res[1], res[2]) if res is not None else None

    async def _grid(self, cols: int = 96, rect: list[float] | None = None) -> bytes | None:
        res = await self._grid_with_dims(cols, rect)
        return res[0] if res is not None else None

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
            replace = bool(op.get("replace"))
            if r.get("verified") is True and now is not None:
                return f"Typed; field now contains '{(now or '')[:60]}'", False
            if "focused" in r and (replace or want) and r.get("verified") is not True:
                if now is None:
                    return "Field value unreadable after typing; verify on screen before continuing", True
                if r.get("focused") is False:
                    return "Cannot verify entered text: target field ownership could not be confirmed", True
                return f"Text did not enter accurately; field currently contains '{now[:60]}'", True
            if r.get("secure") is True:
                if replace or want:
                    # Native Swift sets verified=True for every proven secure clear/replace/append;
                    # without it (missing pre/post AX read or unconfirmed clear/mask change), fail closed!
                    return "Cannot verify secure field entry; verify before continuing", True
                return "Typed", False
            if now is None:
                if replace or want:
                    return "Field value unreadable after typing; verify on screen before continuing", True
                return "Typed", False
            if (replace or want) and (r.get("truncated") is True or ("secure" in r and len(now) >= 400)):
                # When the AX receipt value is or may be clipped at Swift's 400-char prefix cap,
                # Python cannot prove tail characters (including non-whitespace after 400 spaces!)
                # without native Swift's full-value `verified=True` proof -> fail closed!
                return "Cannot verify truncated field value without native verification", True
            norm_want = want.replace("\r\n", "\n").replace("\r", "\n")
            norm_now = now.replace("\r\n", "\n").replace("\r", "\n")
            if replace and want == "":
                if now != "":
                    return f"Field did not clear accurately; field currently contains '{now[:60]}'", True
                return "Cleared field", False
            if replace and not want.strip():
                if norm_now == norm_want:
                    return f"Typed; field now contains '{now[:60]}'", False
                return f"Text did not enter accurately; field currently contains '{now[:60]}'", True
            if want and op.get("enter") and not now.strip():
                return "Text did not enter accurately; field was empty before Enter was pressed", True
            if not want:
                return "Typed", False
            if is_masked_password(now, want, secure=r.get("secure")):
                return f"Typed into masked field ({len(now)} masked chars for {len(want)} input chars)", False
            if len(norm_want) > 400:
                return "Cannot verify text longer than 400 characters without native verification", True
            if replace:
                matched = norm_now == norm_want
            else:
                # Append mode: fail closed if native Swift pre-read was unavailable; when `before` is
                # present, require exact insertion reconstruction so an earlier match never masks a bad paste.
                before_val = r.get("before")
                if "secure" in r and before_val is None:
                    return "Cannot verify append without pre-paste field reading; verify before continuing", True
                matched = False
                if before_val is not None:
                    norm_before = before_val.replace("\r\n", "\n").replace("\r", "\n")
                    if norm_now != norm_before and len(norm_now) == len(norm_before) + len(norm_want):
                        idx = norm_now.find(norm_want)
                        while idx >= 0:
                            if norm_now[:idx] + norm_now[idx + len(norm_want) :] == norm_before:
                                matched = True
                                break
                            idx = norm_now.find(norm_want, idx + 1)
                else:
                    needle = norm_want[:400]
                    if needle:
                        if not needle.strip():
                            matched = norm_now.endswith(needle) or (needle in norm_now)
                        elif norm_now == needle or norm_now.endswith(needle):
                            matched = True
                        else:
                            idx = norm_now.find(needle)
                            while idx >= 0:
                                left_ok = idx == 0 or not (norm_now[idx - 1].isalnum() and needle[0].isalnum())
                                end = idx + len(needle)
                                right_ok = end == len(norm_now) or not (norm_now[end].isalnum() and needle[-1].isalnum())
                                if left_ok and right_ok:
                                    matched = True
                                    break
                                idx = norm_now.find(needle, idx + 1)
            if matched:
                return f"Typed; field now contains '{now[:60]}'", False
            return f"Text did not enter accurately; field currently contains '{now[:60]}'", True
        if before is None:
            if op.get("op") == "paste_image":
                return "Graphic paste unverified (screen observation unavailable)", True
            return "OK", False
        cur = after if after is not None else await self._grid(240, rect)
        if cur is None or len(before) != len(cur):
            if op.get("op") == "paste_image":
                return "Graphic paste unverified (screen observation unavailable or malformed)", True
            return "OK", False
        n = self._moved(before, cur)
        if n == 0:
            if op.get("op") == "scroll":
                return "No scroll effect: screen unchanged (may be at end or needs target region)", True
            if op.get("op") == "paste_image":
                return "Graphic did not paste: focus an editable document body first", True
            if op.get("op") == "key":
                return "Pressed key; screen unchanged", False
            if op.get("op") == "release":
                return "Released", False
            return "Executed, but screen did not change (target may already be active or click missed)", True
        if op.get("op") == "paste_image":
            return "Graphic pasted; screen changed", False
        return "OK; screen changed", False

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
            return [], "no screenshot available"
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
        for n, st in enumerate((a.get("strokes") or [])[:24], 1):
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
                return [], f"invalid stroke #{n} parameters"
            if len(px) < 2:
                continue
            if safe and not all(safe[0] <= x <= safe[2] and safe[1] <= y <= safe[3] for x, y in px):
                kx, ky = (1000 / s["width"], 1000 / s["height"]) if places.scaled(self.precise.spec) else (1, 1)
                return [], (
                    f"stroke #{n} exceeds canvas bounds (drawable area x {safe[0] * kx:.0f}..{safe[2] * kx:.0f}, "
                    f"y {safe[1] * ky:.0f}..{safe[3] * ky:.0f}; avoid toolbars); nothing drawn, scale or shift"
                )
            paths.append([[round(s["origin_x"] + x * k, 1), round(s["origin_y"] + y * k, 1)] for x, y in px])
        return paths, "" if paths else "no drawable strokes"

    def _risky(self, op: dict, flagged: bool = False) -> str | None:
        """Trust the planner's structured `irreversible` flag rather than regexing user prose."""
        if not flagged:
            return None
        name = op.get("name_hint") or ""
        if op.get("op") in ("press", "click", "double", "right") and op.get("id") is not None and not name:
            name = next((e.get("name") or "" for e in self.obs.get("elements", []) if e["id"] == op["id"]), "")
        t = op.get("text", "")
        if op.get("op") == "type":
            return f"submit '{t[:12]}{'...' if len(t) > 12 else ''}'"
        return f"execute '{name[:12] or op.get('combo') or 'action'}' (irreversible)"

    async def _perform(
        self,
        op: dict,
        irreversible: bool = False,
        *,
        origin_gen: int | None = None,
        origin_lease: tuple[str, int] | None = None,
    ) -> tuple[bool, str, bool]:
        """Run one desktop action with minimal latency, strict speech-gate enforcement, and verification."""
        self._last_act_field_token = None
        self._last_act_focus_lost = False
        self._last_act_verified_value: str | None = None
        self._last_act_full_replace_verified = False
        self._last_act_appended_end = False
        self._last_act_before_val: str | None = None
        self._last_act_before_truncated = False
        self._last_act_before_unchanged = False
        self._last_act_before_sha256: str | None = None
        self._last_act_value_sha256: str | None = None
        self._last_act_obs_before_val: str | None = None
        self._last_act_may_have_mutated = False
        orig_ctx = getattr(self, "_perform_origin", None)
        self._perform_origin = None
        origin_turn = None
        if origin_gen is None and isinstance(orig_ctx, tuple):
            if len(orig_ctx) >= 3:
                origin_gen, origin_lease, origin_turn = orig_ctx[0], orig_ctx[1], orig_ctx[2]
            else:
                origin_gen, origin_lease = orig_ctx
        gen0 = getattr(self, "_gen", 0) if origin_gen is None else origin_gen
        arbiter = getattr(self, "arbiter", None)
        lease0 = getattr(self, "_active_lease", None) if origin_lease is None else origin_lease
        if getattr(self, "_gen", 0) != gen0:
            return False, "Stopped", False
        if origin_turn is not None and getattr(self, "turn", None) != origin_turn:
            return False, "Stopped", False
        temp_lease: tuple[str, int] | None = None
        if arbiter is not None and lease0 is None:
            ep = arbiter.acquire("s1_fast")
            if ep is None:
                return False, "Stopped", False
            lease0 = ("s1_fast", ep)
            temp_lease = lease0
        epoch0 = lease0[1] if lease0 is not None else (arbiter.epoch if arbiter is not None else None)

        def _preempted() -> bool:
            if getattr(self, "_gen", 0) != gen0:
                return True
            if origin_turn is not None and getattr(self, "turn", None) != origin_turn:
                return True
            if getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False):
                return True
            if arbiter is not None:
                if lease0 is not None:
                    if not arbiter.valid(lease0[0], lease0[1]):
                        return True
                else:
                    return True
            return False

        try:
            return await self._perform_leased(op, irreversible, gen0, lease0, _preempted)
        finally:
            if temp_lease is not None and arbiter is not None:
                arbiter.release(temp_lease[0], epoch=temp_lease[1])

    async def _perform_leased(self, op: dict, irreversible: bool, gen0: int, lease0, _preempted) -> tuple[bool, str, bool]:

        gate = getattr(self, "_audio_gate", None)
        if gate is not None and not gate.is_set():
            await gate.wait()
        if _preempted():
            return False, "Stopped", False
        # Target the exact window PID the planner just observed (falling back to work_pid)
        # so mid-action focus races are blocked without stale-PID lockouts after user app switches.
        target_pid = int((self.obs or {}).get("pid") or self.work_pid or 0)
        if op["op"] in ("type", "key", "paste_image") and target_pid:
            op["expect_pid"] = target_pid
        obs_gen = (self.obs or {}).get("obs_gen")
        if op.get("id") is not None and isinstance(obs_gen, int) and "expect_obs_gen" not in op:
            op["expect_obs_gen"] = obs_gen
        label = describe(op, self.obs)
        risky = self._risky(op, irreversible) if op["op"] not in ("hover", "select", "scroll", "mark") else None
        confirm_s = float(self.rt.get("confirm_s", 1.2))
        if risky:
            self.did_risky = True
            if confirm_s > 0:
                self.log(f"realtime: pausing {confirm_s:.1f}s before {risky}")
                await self.hands.status("acting", f"About to {risky} - press Esc twice to cancel", self.steps + [label])
                end_t = time.perf_counter() + confirm_s
                while time.perf_counter() < end_t:
                    if _preempted():
                        return False, "Stopped", False
                    if gate is not None and not gate.is_set():
                        rem = max(0.0, end_t - time.perf_counter())
                        while not gate.is_set():
                            await gate.wait()
                        if _preempted():
                            return False, "Stopped", False
                        # Preserve full remaining confirmation time after speech pause resumes!
                        end_t = time.perf_counter() + rem
                        continue
                    await asyncio.sleep(min(0.05, max(0.005, end_t - time.perf_counter())))
        # Re-enforce speech gate, generation lock, and arbiter lease immediately before physical actuation!
        while gate is not None and not gate.is_set():
            await gate.wait()
        if _preempted():
            return False, "Stopped", False
        # Always display the actual accepted action label — never stale overheard ASR caption text!
        await self.hands.status("acting", label, self.steps + [label])
        if _preempted():
            return False, "Stopped", False
        if not self.t_first_action:
            self.t_first_action = time.perf_counter()
            self.log(f"realtime: first action {(self.t_first_action - self.t_stop) * 1000:.0f} ms after speech end")
        rect = self._win_rect()
        need_grid = op["op"] in ("click", "press", "double", "right", "scroll", "drag", "paste_image")
        before = await self._grid(240, rect) if need_grid else None
        grabbing = op["op"] == "drag" and op.get("hold") and not self.held
        look = await self._look_of(op["path"][0]) if grabbing else None
        if look:
            look = (*look, await self._spot(op["path"][-1], look[1]), await self._spot(op["path"][0], 24))
        # Final gate, generation, lease, stop, and redirect check AFTER all awaits right before native dispatch!
        while gate is not None and not gate.is_set():
            await gate.wait()
        if _preempted() or getattr(self, "_audio_redirect", False):
            return False, "Stopped", False
        last_target = getattr(self, "_last_type_target", None)
        act_op = {k: v for k, v in op.items() if k != "name_hint"}
        _BOOL_KEYS: dict[str, tuple[str, ...]] = {
            "type": ("enter", "replace", "keys"),
            "click": ("double", "right", "quick"),
            "double": ("quick",),
            "right": ("quick",),
            "hover": ("quick",),
            "drag": ("check", "hold"),
        }
        for bk in _BOOL_KEYS.get(str(op.get("op") or ""), ()):
            if bk in act_op and not isinstance(act_op[bk], bool):
                act_op[bk] = _strict_bool(act_op[bk], False)
        type_enter = bool(act_op.get("enter"))
        type_replace = bool(act_op.get("replace"))
        type_text = str(act_op.get("text") or "")
        is_bare_enter_type = (
            op["op"] == "type"
            and type_enter
            and (not type_text)
            and (not type_replace)
        )
        is_refocus_enter_type = is_bare_enter_type and (act_op.get("id") is not None)
        is_submit = (
            op["op"] == "key" and is_submit_combo(str(act_op.get("combo") or ""))
        ) or is_bare_enter_type
        ledger_pre = getattr(self, "_edit_ledger", None)
        obs_editable_ids = editable_element_ids(getattr(self, "obs", None))
        req_text = getattr(self, "request", None)
        if is_submit and ledger_pre is not None:
            sub_slot = ("id", act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
            if ledger_pre.has_unresolved_for_slot(sub_slot):
                msg = "target field does not yet match all required edits in order"
                self.steps.append(f"{label} (failed: {msg})")
                self.notes.append(f"{label}: failed, {msg}")
                return False, f"failed: {msg}", True
            act_op.update(ledger_pre.native_submit_guards(slot=sub_slot, is_inline=False, task_text=req_text))
        if op["op"] == "type" and type_enter and (type_replace or type_text) and ledger_pre is not None:
            pre_slot = ("id", act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
            if type_replace and (ledger_pre.has_unresolved() or ledger_pre.has_completed_obligations()):
                act_op["read_before"] = True
            inline_blocked, exp_comp, exp_pend = ledger_pre.inline_submit_precheck(
                pre_slot,
                text=type_text,
                replace=type_replace,
                task_text=req_text,
                editable_ids=obs_editable_ids,
            )
            if inline_blocked:
                if not type_replace and type_text:
                    ledger_pre.record_failure(
                        pre_slot,
                        type_text,
                        False,
                        obs_before_vals=editable_element_values(getattr(self, "obs", None)),
                        task_text=req_text,
                        editable_ids=obs_editable_ids,
                    )
                msg = "target field does not yet match all required edits in order"
                self.steps.append(f"{label} (failed: {msg})")
                self.notes.append(f"{label}: failed, {msg}")
                return False, f"failed: {msg}", True
            if exp_comp is not None:
                act_op["expect_composed_value"] = exp_comp
            if exp_pend is not None:
                act_op["expect_pending_appends"] = exp_pend
            act_op.update(
                ledger_pre.native_submit_guards(
                    slot=pre_slot,
                    text=type_text,
                    replace=type_replace,
                    is_inline=True,
                    task_text=req_text,
                )
            )
        elif (
            op["op"] == "type"
            and (type_replace or type_text)
            and not type_enter
            and ledger_pre is not None
            and (ledger_pre.has_unresolved() or ledger_pre.has_completed_obligations())
        ):
            pre_slot = ("id", act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
            if type_replace:
                act_op["read_before"] = True
            _, _, exp_pend = ledger_pre.inline_submit_precheck(
                pre_slot,
                text=type_text,
                replace=type_replace,
                task_text=req_text,
                editable_ids=obs_editable_ids,
            )
            if exp_pend is not None:
                act_op["expect_pending_appends"] = exp_pend
            guards_draft = ledger_pre.native_submit_guards(
                slot=pre_slot,
                text=type_text,
                replace=type_replace,
                is_inline=True,
                task_text=req_text,
            )
            for gk in (
                "expect_pending_appends",
                "expect_pending_appends_by_token",
                "expect_pending_last",
                "expect_pending_parts",
                "expect_pending_allowed_tail",
                "expect_pending_last_by_token",
                "expect_pending_parts_by_token",
                "expect_pending_allowed_tail_by_token",
                "unresolved_tokens",
            ):
                if gk in guards_draft:
                    act_op[gk] = guards_draft[gk]
        if is_submit and isinstance(last_target, dict):
            blocked_submit = (
                last_target.get("unverified")
                or (last_target.get("focus_lost") and not is_refocus_enter_type)
            )
            if blocked_submit:
                # Keep _last_type_target intact until explicit refocus / new type / reset so retries stay guarded.
                msg = str(
                    last_target.get("reason")
                    or (
                        "entered text did not verify in target field; re-enter or verify before pressing Enter"
                        if last_target.get("unverified") and not last_target.get("focus_lost")
                        else "keyboard focus left target field after typing; verify focus before pressing Enter"
                    )
                )
                self.steps.append(f"{label} (failed: {msg})")
                self.notes.append(f"{label}: failed, {msg}")
                return False, f"failed: {msg}", True
            if not is_refocus_enter_type:
                if last_target.get("id") is not None:
                    act_op["expect_focus_id"] = last_target["id"]
                act_op["expect_focused_type"] = True
            if (
                isinstance(last_target.get("value"), str)
                and not last_target.get("secure")
                and (not is_refocus_enter_type or last_target.get("id") in (None, act_op.get("id")))
            ):
                act_op["expect_focus_value"] = last_target["value"]
                if last_target.get("truncated"):
                    act_op["expect_focus_truncated"] = True
        self._last_act_field_token = None
        self._last_act_focus_lost = False
        self._last_act_verified_value = None
        self._last_act_full_replace_verified = False
        self._last_act_appended_end = False
        self._last_act_before_val = None
        self._last_act_before_truncated = False
        self._last_act_before_unchanged = False
        self._last_act_before_sha256 = None
        self._last_act_value_sha256 = None
        self._last_act_obs_before_val = None
        self._last_act_may_have_mutated = False
        self._last_act_pending_satisfied = None
        r = await self.hands.act(act_op)
        # Never let a delayed receipt from a preempted/cancelled Task A mutate Task B's held drag,
        # step log, obs, or focus state!
        if _preempted():
            return False, "Stopped", False
        self._last_act_field_token = r.get("field_token") if isinstance(r.get("field_token"), int) else None
        if op["op"] == "type":
            self._last_act_pending_satisfied = (
                r.get("pending_appends_satisfied")
                if isinstance(r.get("pending_appends_satisfied"), bool)
                else None
            )
            self._last_act_focus_lost = bool(
                r.get("focused") is False
                or (not r.get("ok") and "keyboard focus left" in str(r.get("error") or "").lower())
            )
            if not r.get("secure"):
                if isinstance(r.get("before"), str):
                    self._last_act_before_val = r["before"]
                    self._last_act_before_truncated = bool(r.get("before_truncated"))
                eid_t = act_op.get("id")
                if eid_t is not None and isinstance(getattr(self, "obs", None), dict):
                    for el in self.obs.get("elements") or ():
                        if el.get("id") == eid_t:
                            if not (el.get("secure") or el.get("subrole") == "AXSecureTextField"):
                                v0 = el.get("value")
                                if isinstance(v0, str) and len(v0) < 400 and not (v0 and all(c in "*\u2022\u25cf\u2219" for c in v0)):
                                    self._last_act_obs_before_val = v0
                            break
            err_low_t = str(r.get("error") or "").lower()
            self._last_act_may_have_mutated = bool(
                r.get("ok")
                or not err_low_t.startswith(("refused:", "stale:", "keyboard focus left", "no element", "aborted"))
            )
            if r.get("ok") and r.get("verified") is True and not r.get("secure"):
                if isinstance(r.get("value"), str) and not r.get("truncated"):
                    self._last_act_verified_value = r["value"]
                self._last_act_full_replace_verified = bool(type_replace)
                self._last_act_appended_end = bool((not type_replace) and r.get("appended_end") is True)
                self._last_act_before_unchanged = bool(r.get("before_unchanged"))
                self._last_act_before_sha256 = r["before_sha256"] if isinstance(r.get("before_sha256"), str) else None
                self._last_act_value_sha256 = r["value_sha256"] if isinstance(r.get("value_sha256"), str) else None
        if op["op"] == "type":
            if r.get("ok") and act_op.get("id") is not None:
                self._focus_slot = ("id", act_op["id"])
            is_noop_type = (not type_text) and (not type_replace) and (not type_enter)
            if is_noop_type:
                # A pure no-op type (empty text, no replace, no enter) never alters field state or
                # unlocks an existing focus/verification guard.
                pass
            elif is_bare_enter_type:
                if r.get("ok"):
                    self._last_type_target = None
            elif r.get("ok") and not type_enter:
                paste_unverified = bool((type_replace or type_text) and not r.get("verified"))
                self._last_type_target = {
                    "id": act_op.get("id"),
                    "focus_lost": (r.get("focused") is False),
                    "unverified": paste_unverified,
                    "value": None if paste_unverified else (r.get("value") if isinstance(r.get("value"), str) else None),
                    "truncated": bool(r.get("truncated")),
                    "secure": bool(r.get("secure")),
                    **(
                        {"reason": "cannot verify entered text before Enter (field value unreadable)"}
                        if (paste_unverified and r.get("value") is None)
                        else {}
                    ),
                }
            elif not r.get("ok"):
                # A rejected inline Enter or failed type MUST retain a fail-closed guard so a
                # subsequent bare Return retry without refocusing can never submit another field.
                err_s = str(r.get("error") or "typing did not complete safely; refocus before pressing Enter")
                focus_only_fail = (
                    "keyboard focus left" in err_s.lower()
                    and isinstance(r.get("value"), str)
                )
                self._last_type_target = {
                    "id": act_op.get("id"),
                    "focus_lost": True,
                    "unverified": not focus_only_fail,
                    "value": r.get("value") if focus_only_fail else None,
                    "truncated": bool(r.get("truncated")) if focus_only_fail else False,
                    "secure": bool(r.get("secure")),
                    "reason": err_s,
                }
            else:
                self._last_type_target = None
        elif op["op"] == "key":
            # Only a SUCCEEDING submit key clears the pending type guard; navigation/non-submit keys
            # (e.g. Left arrow) and rejected submits never drop field ownership or fail-closed locks.
            if is_submit and r.get("ok"):
                self._last_type_target = None
            if r.get("ok"):
                kparts = [p.strip().lower() for p in str(act_op.get("combo") or "").split("+") if p.strip()]
                if any(p in ("tab", "escape", "esc", "f6") for p in kparts):
                    self._focus_gen = int(getattr(self, "_focus_gen", 0)) + 1
                    self._focus_slot = ("moved", self._focus_gen)
        elif r.get("ok") and op["op"] not in ("hover", "mark", "capture_window", "scroll", "release", "hold"):
            if op["op"] in ("click", "double", "right", "press", "select"):
                if act_op.get("id") is not None:
                    self._focus_slot = ("id", act_op["id"])
                elif act_op.get("x") is not None and act_op.get("y") is not None:
                    self._focus_slot = ("xy", round(float(act_op["x"])), round(float(act_op["y"])))
                else:
                    self._focus_gen = int(getattr(self, "_focus_gen", 0)) + 1
                    self._focus_slot = ("moved", self._focus_gen)
            # Refocus clicks restore focus (`focus_lost=False`), rebind a confirmed ID when
            # initial typing had no ID, preserve verified expected content, and never clear an
            # unverified paste lock.
            cur_target = getattr(self, "_last_type_target", None)
            if op["op"] in ("click", "double", "right", "press", "select") and isinstance(cur_target, dict):
                if cur_target.get("unverified"):
                    pass
                elif isinstance(cur_target.get("value"), str) and (
                    act_op.get("id") is None
                    or cur_target.get("id") is None
                    or act_op.get("id") == cur_target.get("id")
                ):
                    rebound_id = act_op.get("id") if (cur_target.get("id") is None and act_op.get("id") is not None) else cur_target.get("id")
                    self._last_type_target = {**cur_target, "id": rebound_id, "focus_lost": False}
                else:
                    self._last_type_target = None
            else:
                self._last_type_target = None
        if grabbing and r.get("held"):
            start, end = op["path"][0], op["path"][-1]
            if await self._followed(start, end, look):
                if not _preempted():
                    await self.hands.act({"op": "release"})
            else:
                if not _preempted():
                    self.held = {"at": list(end)}
        elif self.held and r.get("held"):
            if not _preempted():
                self.held["at"] = list(op["path"][-1])
        else:
            if not _preempted():
                self.held = None
        if _preempted():
            return False, "Stopped", False
        self.t_last_act = time.perf_counter()
        self.last_point = self._landing(op)
        ok = bool(r.get("ok"))
        if ok and op["op"] in ("open", "url", "open_path") and r.get("pid"):
            self.work_pid = int(r["pid"])
            # Update observed PID immediately so subsequent shortcuts in the same batch target the newly opened app!
            if isinstance(self.obs, dict):
                self.obs = {**self.obs, "pid": self.work_pid, **({"app": op["app"]} if op.get("app") else {})}
        elif ok and op["op"] == "key" and str(op.get("combo") or "").strip().lower() in ("cmd+space", "command+space", "super+space", "meta+space"):
            # Spotlight spawns an out-of-process overlay; pause briefly and drop prior app PID lock.
            await asyncio.sleep(0.22)
            self.work_pid = 0
            if isinstance(self.obs, dict):
                self.obs = {**self.obs, "pid": 0}
        elif ok and op["op"] in ("press", "click", "double", "right"):
            await self._follow_front()
            if _preempted():
                return False, "Stopped", False
        self.steps.append(label + ("" if ok else f" (failed: {r.get('error')})"))
        if not ok:
            err_msg = str(r.get("error") or "")
            if err_msg.startswith("refused:"):
                self.work_pid = 0
            self.notes.append(f"{label}: failed, {err_msg}")
            return False, f"failed: {err_msg}", False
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
        if _preempted():
            return False, "Stopped", False
        self.faint = self.faint and not dead
        if self.faint:
            note = "Minimal visual change (possibly hover only); verify whether it took effect"
        if self.held:
            note, dead = (
                "Button still held: dragged item did not reach pointer (red cross). Inspect its location and use "
                '{"type": "carry", "now": [current center x, y], "to": [target center x, y]} to continue, '
                'or {"type": "release"} when in place',
                False,
            )
        if _preempted():
            return False, "Stopped", False
        self.notes.append(f"{label}: {note}")
        self.no_use = label if dead else ""
        return True, note, dead

    async def _drive_act(self, act: dict) -> tuple[str, str, bool]:
        """Dispatch one structured driver action and return `(label, note, had_no_effect)`."""
        exec_gen = getattr(self, "_gen", 0)
        exec_lease = getattr(self, "_active_lease", None)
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
                    return "Wait", "Interrupted wait due to stop/new speech", False
                if self.audio_feed:
                    ev_res = await self._poll_audio()
                    if ev_res == "stop":
                        return "Wait", "Interrupted wait due to stop speech", False
                    if ev_res == "redirect":
                        self._audio_redirect = True
                        return "Wait", "Interrupted wait due to new speech", False
                await asyncio.sleep(min(0.10, max(0.01, end_t - time.perf_counter())))
            return "Wait", "Waited briefly", False
        if kind == "zoom":
            rect = act.get("rect")
            if not isinstance(rect, list) or len(rect) != 4:
                return "Zoom", "requires rect=[left, top, width, height]", True
            try:
                rx, ry, rw, rh = (float(v) for v in rect)
                if rw < 16 or rh < 16:
                    return "Zoom", "zoom rect too small (min 16x16)", True
                ring = getattr(self.hands, "ring", None)
                bf = ring.latest() if ring is not None else None
                # Prefer a true native high-DPI region capture on macOS so small UI/boards get real Retina pixels!
                if bf is None and self.shot and self.shot.get("pt_per_px"):
                    s = self.shot
                    k = float(s["pt_per_px"])
                    ox, oy = float(s.get("origin_x") or 0.0), float(s.get("origin_y") or 0.0)
                    sw, sh = float(s.get("width") or 1600), float(s.get("height") or 1000)
                    rx = max(0.0, min(sw - 16.0, rx))
                    ry = max(0.0, min(sh - 16.0, ry))
                    rw = max(16.0, min(sw - rx, rw))
                    rh = max(16.0, min(sh - ry, rh))
                    screen_rect = [ox + rx * k, oy + ry * k, rw * k, rh * k]
                    ruler_bounds = [rx, ry, rx + rw, ry + rh]
                    try:
                        native_crop = await asyncio.wait_for(
                            self.hands.call(
                                "/screenshot",
                                {
                                    "rect": screen_rect,
                                    "max_width": 1280,
                                    "quality": 0.85,
                                    "ruler_mode": "px",
                                    "ruler_bounds": ruler_bounds,
                                },
                            ),
                            3.0,
                        )
                    except Exception:
                        native_crop = None
                    if isinstance(native_crop, dict) and native_crop.get("image"):
                        from .zoom import ZoomRegion

                        self.zoom_region = ZoomRegion(
                            x=int(round(rx)),
                            y=int(round(ry)),
                            w=int(round(rw)),
                            h=int(round(rh)),
                            screen_w=int(round(sw)),
                            screen_h=int(round(sh)),
                            image_b64=str(native_crop["image"]),
                            out_w=int(native_crop.get("width") or 1280),
                            out_h=int(native_crop.get("height") or 800),
                        )
                        return f"Zoom {rect}", "Captured native high-DPI magnified crop with full-screenshot pixel ticks; act directly in screenshot coordinates", False
                import cv2
                import numpy as np

                rgb = None
                if bf is not None:
                    rgb = bf.rgb
                    s = self.shot or {}
                    k = float(s.get("pt_per_px") or 1.0)
                    ox, oy = float(s.get("origin_x") or 0.0), float(s.get("origin_y") or 0.0)
                    rect_native = [ox + rx * k, oy + ry * k, rw * k, rh * k]
                elif self.shot and self.shot.get("image"):
                    arr = cv2.imdecode(np.frombuffer(base64.b64decode(self.shot["image"]), np.uint8), cv2.IMREAD_COLOR)
                    if arr is not None:
                        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    rect_native = [rx, ry, rw, rh]
                if rgb is None:
                    return "Zoom", "no image available", True
                self.zoom_region = make_zoom(rgb, rect_native)
                return f"Zoom {rect}", "Captured magnified crop with full-screen coordinate ticks; inspect before acting", False
            except Exception as exc:
                return "Zoom", f"failed: {exc}", True
        if kind == "find_files":
            op = {
                "op": "find_files",
                "query": str(act.get("query") or "").strip(),
                "ext": str(act.get("ext") or "").strip(),
                "dir": str(act.get("dir") or "").strip(),
                "limit": max(1, min(40, int(act.get("limit") or 15))),
            }
            label = describe(op, self.obs)
            r = await self.hands.act(op)
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not r.get("ok"):
                err = str(r.get("error") or "file search failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            files = r.get("files") or []
            if not files:
                note = "No matching files found in user home directories"
            else:
                lines = [
                    f"- {f.get('path')} ({f.get('size_kb', 0)} KB, modified {f.get('modified', '')})"
                    for f in files[:20]
                    if isinstance(f, dict) and f.get("path")
                ]
                note = f"Found {len(files)} file(s) (most recent first):\n" + "\n".join(lines)
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "open_url":
            url = str(act.get("url") or "").strip()
            if not url:
                return "Open URL", "missing url; not executed", True
            op = {"op": "url", "url": url}
            self._perform_origin = (exec_gen, exec_lease)
            try:
                ok, note, dead = await self._perform(op, False)
            finally:
                self._perform_origin = None
            return describe(op, self.obs), note, dead or not ok
        if kind == "open_path":
            path = str(act.get("path") or "").strip()
            if not path:
                return "Open path", "missing path; not executed", True
            op = {
                "op": "open_path",
                "path": path,
                "reveal": _strict_bool(act.get("reveal"), False),
                **({"app": str(act["app"]).strip()} if act.get("app") else {}),
            }
            self._perform_origin = (exec_gen, exec_lease)
            try:
                ok, note, dead = await self._perform(op, False)
            finally:
                self._perform_origin = None
            return describe(op, self.obs), note, dead or not ok
        if kind == "recall":
            q = str(act.get("query") or "all_speech").strip()
            res = self.history_store.recall(q, max_frames=3)
            self.recall_context = (res.format_text(), res.images)
            return f"Recall {q[:30]}", f"Retrieved {len(res.lines)} entries and {len(res.images)} keyframes", False
        if kind == "solve":
            if not self.system2_cfg.get("allow_solve", True):
                return "Solve", "solve is disabled in current mode", True
            try:
                out = await code_brain.run_solve_async(str(act.get("code") or ""), timeout_s=3.0)
                return "Solve", f"Output:\n{out}", False
            except Exception as exc:
                return "Solve", f"error: {exc}", True
        if kind == "shell":
            if not self.system2_cfg.get("allow_shell", False):
                return "shell", "shell is disabled in current mode; use GUI actions or solve instead", True
            cmd = str(act.get("cmd") or "").strip()
            if hasattr(self.hands, "run_shell"):
                res = await self.hands.run_shell(cmd)
            else:
                res = await code_brain.run_shell(cmd)
            self.steps.append(f"Shell {cmd[:32]}")
            return f"shell {cmd[:40]}", f"exit={res['exit_code']}:\n{res['output'][:1500]}", not res["ok"]
        if kind == "draw":
            # Normalize split ellipse forms like {"ellipse": [cx, cy], "rx": ..., "ry": ...}
            norm_strokes = []
            for st in act.get("strokes") or []:
                if isinstance(st, dict) and isinstance(st.get("ellipse"), list) and len(st["ellipse"]) == 2 and "rx" in st and "ry" in st:
                    st = {**st, "ellipse": [st["ellipse"][0], st["ellipse"][1], st["rx"], st["ry"]]}
                norm_strokes.append(st)
            paths, why = self._strokes({"strokes": norm_strokes})
            if not paths:
                return "Draw", "not drawn: " + why, True
            gen0 = getattr(self, "_gen", 0)
            arbiter = getattr(self, "arbiter", None)
            lease0 = getattr(self, "_active_lease", None)
            epoch0 = arbiter.epoch if arbiter is not None else None
            gate = getattr(self, "_audio_gate", None)

            def _draw_preempted() -> bool:
                if getattr(self, "_gen", 0) != gen0 or (getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False)):
                    return True
                if arbiter is not None:
                    if lease0 is not None:
                        if not arbiter.valid(lease0[0], lease0[1]):
                            return True
                    else:
                        if arbiter.owner != "idle":
                            return True
                        if epoch0 is not None and arbiter.epoch != epoch0:
                            return True
                return False

            blank = False
            drawn = 0
            for path in paths:
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if _draw_preempted():
                    if drawn:
                        self.steps.append(f"Draw {drawn} strokes (stopped)")
                    return "Draw", "Stopped", True
                r = await self.hands.act({"op": "drag", "path": path, "check": True})
                if not r.get("ok"):
                    err = r.get("error") or "stroke failed"
                    if drawn:
                        self.steps.append(f"Draw {drawn} strokes (failed: {err})")
                    return "Draw", f"failed: {err}", True
                drawn += 1
                self.last_point = path[-1]
                blank = blank or r.get("marked") is False
            self.steps.append(f"Draw {drawn} strokes")
            return f"Draw {drawn} strokes", "No mark appeared; area is not drawable right now" if blank else "Drawn", blank
        if kind == "paste_svg":
            svg = str(act.get("svg") or "").strip()
            if not svg or "<svg" not in svg.lower():
                return "Paste graphic", "missing valid <svg>...</svg> markup", True
            w = max(128, min(1600, int(act.get("width") or 512)))
            h = max(128, min(1600, int(act.get("height") or 512)))
            op = {"op": "paste_image", "svg": svg, "width": w, "height": h}
            ok, note, dead = await self._perform(op, False)
            return "Paste graphic", note, dead or not ok
        if kind == "click":
            if not tgt:
                return "Click", "missing target", True
            is_right = _strict_bool(act.get("right"), False)
            is_double = _strict_bool(act.get("double"), False)
            extra_click: dict = {}
            if eid is None and not is_right and at and at.get("x") is not None and at.get("y") is not None and isinstance(getattr(self, "obs", None), dict):
                px, py = float(at["x"]), float(at["y"])
                best_eid_c, best_dist_c, best_role_c = None, 1e9, ""
                for el in self.obs.get("elements") or ():
                    ex, ey, el_id = el.get("x"), el.get("y"), el.get("id")
                    if el_id is None or ex is None or ey is None:
                        continue
                    ew, eh = el.get("w"), el.get("h")
                    in_box = (
                        abs(px - float(ex)) <= float(ew) / 2.0 and abs(py - float(ey)) <= float(eh) / 2.0
                        if (ew is not None and eh is not None and float(ew) > 0 and float(eh) > 0)
                        else (abs(px - float(ex)) <= 24.0 and abs(py - float(ey)) <= 24.0)
                    )
                    if in_box:
                        dist = (px - float(ex)) ** 2 + (py - float(ey)) ** 2
                        if dist < best_dist_c:
                            best_dist_c, best_eid_c, best_role_c = dist, el_id, str(el.get("role") or "")
                if best_eid_c is not None and best_role_c in ("TextField", "TextArea", "ComboBox", "SearchField", "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"):
                    extra_click["expect_target_id"] = best_eid_c
                    if self.obs.get("obs_gen") is not None:
                        extra_click["expect_obs_gen"] = self.obs["obs_gen"]
                    if self.obs.get("pid"):
                        extra_click["expect_pid"] = int(self.obs["pid"])
            op = (
                {"op": "right" if is_right else "press" if not is_double else "double", **tgt}
                if eid is not None
                else {
                    "op": "right" if is_right else "double" if is_double else "click",
                    **tgt,
                    **extra_click,
                    "name_hint": f"point ({self._told_at(act)})",
                }
            )
        elif kind == "type":
            # When coordinates target an observed AX element, bind its element id directly on
            # `type`; otherwise pass x, y directly on `type` so native Swift clicks and verifies
            # that keyboard focus landed inside the clicked field's AX frame atomically.
            if eid is None and at and at.get("x") is not None and at.get("y") is not None and isinstance(getattr(self, "obs", None), dict):
                px, py = float(at["x"]), float(at["y"])
                best_eid = None
                best_dist = 1e9
                for el in self.obs.get("elements") or ():
                    ex, ey = el.get("x"), el.get("y")
                    el_id = el.get("id")
                    if el_id is None or ex is None or ey is None:
                        continue
                    ew, eh = el.get("w"), el.get("h")
                    if ew is not None and eh is not None and float(ew) > 0 and float(eh) > 0:
                        if abs(px - float(ex)) <= float(ew) / 2.0 and abs(py - float(ey)) <= float(eh) / 2.0:
                            dist = (px - float(ex)) ** 2 + (py - float(ey)) ** 2
                            if dist < best_dist:
                                best_dist = dist
                                best_eid = el_id
                    else:
                        if abs(px - float(ex)) <= 24.0 and abs(py - float(ey)) <= 24.0:
                            dist = (px - float(ex)) ** 2 + (py - float(ey)) ** 2
                            if dist < best_dist:
                                best_dist = dist
                                best_eid = el_id
                if best_eid is not None:
                    eid = best_eid
                    at = None
                else:
                    self._perform_origin = (exec_gen, exec_lease)
                    try:
                        ok_f, note_f, dead_f = await self._perform(
                            {
                                "op": "click",
                                "x": at["x"],
                                "y": at["y"],
                                "expect_input_at_point": True,
                                "name_hint": f"field ({self._told_at(act)})",
                            },
                            False,
                        )
                    finally:
                        self._perform_origin = None
                    if dead_f or not ok_f or getattr(self, "_gen", 0) != exec_gen:
                        return f"Click ({self._told_at(act)})", note_f, True
                    arb_chk = getattr(self, "arbiter", None)
                    if arb_chk is not None and exec_lease is not None and not arb_chk.valid(*exec_lease):
                        return f"Click ({self._told_at(act)})", "Stopped", True
                    at = None
            op = {
                "op": "type",
                "text": str(act.get("text") or ""),
                "enter": _strict_bool(act.get("enter"), False),
                "replace": _strict_bool(act.get("replace"), False),
                "keys": _strict_bool(act.get("keystrokes"), False),
                **({"id": eid} if eid is not None else ({"x": at["x"], "y": at["y"]} if at else {})),
            }
        elif kind == "key":
            combo = str(act.get("combo") or "").strip()
            if not combo:
                return "Key", "missing combo; not executed", True
            op = {"op": "key", "combo": combo, "times": max(1, min(100, int(act.get("times") or 1)))}
        elif kind == "scroll":
            op = {"op": "scroll", "dy": max(-300, min(300, int(act.get("dy") or -5))), **tgt}
        elif kind == "drag":
            pts = [self._point({"x": q[0], "y": q[1]}) for q in act.get("path") or [] if len(q) >= 2]
            if len(pts) < 2:
                return "Drag", "needs at least 2 points", True
            # Release cleanly at the end by default (like a real human drag) so board games,
            # sliders, and drag-and-drop never get stuck holding the mouse button hostage;
            # keep hold=True only when explicitly requested by the planner.
            op = {"op": "drag", "path": [[q["x"], q["y"]] for q in pts], "step_us": 3000, "hold": _strict_bool(act.get("hold"), False)}
        elif kind == "carry":
            if not self.held:
                return "Carry", "nothing is currently held; use drag", True
            now, to = act.get("now") or [], act.get("to") or []
            if len(now) < 2 or len(to) < 2:
                return "Carry", "requires now and to", True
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
                return "Open", "missing app name; not executed", True
            if self.installed and app_name not in self.installed:
                norm = normalize_key(app_name)
                hit = next((n for n in self.installed if normalize_key(n) == norm), None)
                if hit:
                    app_name = hit
            front_now = str(self.obs.get("app") or "").strip()
            if front_now and front_now.lower() == app_name.lower() and self.obs.get("window"):
                if self.obs.get("pid"):
                    self.work_pid = int(self.obs["pid"])
                return f"Open {app_name}", "already frontmost", False
            op = {"op": "open", "app": app_name}
        elif kind == "point":
            op = {"op": "mark", "text": str(act.get("text") or "")[:20], "ttl": 7.0, **tgt}
        elif kind == "copy_window":
            op = {"op": "capture_window", "app": str(act.get("app") or "")}
        else:
            return str(kind), "unknown action type", True
        self._perform_origin = (exec_gen, exec_lease)
        try:
            ok, note, dead = await self._perform(op, _strict_bool(act.get("irreversible"), False))
        finally:
            self._perform_origin = None
        return describe(op, self.obs), note, dead or not ok
