"""Low-latency desktop action execution, adaptive settle detection, and drag physics.

Extracted from `realtime.py` to separate physical UI actuation & screen-change
verification from session transport and turn orchestration. Uses zero regexes.
"""

from __future__ import annotations

import asyncio
import base64
import math
import time

from . import code_brain, local_tools, places
from .agent import describe, obs_focus_slot, obs_slot_id, obs_slot_xy
from .hands import Hands
from .semantic_gate import _strict_bool
from .text_utils import clear_scoped_target, editable_element_ids, editable_element_values, has_ambiguous_scope_guard, has_disallowed_key_whitespace, is_masked_password, is_paste_combo, is_paste_hold, is_paste_with_held, is_quit_combo, is_quit_hold, is_submit_combo, key_triggers_quit_with_held, normalize_key, parse_element_id, parse_positive_int, parse_strict_int, record_scoped_target, resolve_scoped_target, text_triggers_paste_with_held, text_triggers_quit_with_held
from .zoom import make_zoom


class ActionExecutorMixin:
    """Mixin providing fast, verified desktop actuation for `RealtimeFront`."""

    def _win_rect(self) -> list[float] | None:
        f = self.obs.get("frame") or []
        return f if len(f) == 4 and f[2] > 80 and f[3] > 60 else None

    @staticmethod
    def _parse_finite_num(raw, field: str = "coord") -> float:
        if isinstance(raw, bool) or raw is None:
            raise ValueError(f"invalid coordinate {field}: {raw!r}")
        if isinstance(raw, (int, float)):
            v = float(raw)
        elif isinstance(raw, str):
            s = raw.strip(" \t")
            if not s:
                raise ValueError(f"invalid coordinate {field}: {raw!r}")
            v = float(s)
        else:
            raise ValueError(f"invalid coordinate {field}: {raw!r}")
        if not math.isfinite(v):
            raise ValueError(f"non-finite coordinate {field}: {raw!r}")
        return v

    def _point(self, a: dict) -> dict:
        """Convert screenshot pixels to screen points, keeping right/bottom endpoints inside half-open display bounds."""
        if "x" not in a or "y" not in a:
            return a
        ax = self._parse_finite_num(a["x"], "x")
        ay = self._parse_finite_num(a["y"], "y")
        s = self.shot
        if not s:
            return {**a, "x": ax, "y": ay}
        k = self._parse_finite_num(s.get("pt_per_px"), "pt_per_px")
        if k <= 0.0:
            raise ValueError(f"non-positive pt_per_px: {k!r}")
        ox = self._parse_finite_num(s.get("origin_x"), "origin_x")
        oy = self._parse_finite_num(s.get("origin_y"), "origin_y")
        px = ox + ax * k
        py = oy + ay * k
        px_raw, py_raw = px, py
        if not math.isfinite(px) or not math.isfinite(py):
            raise ValueError(f"non-finite transformed coordinate: ({px!r}, {py!r})")
        w_pt = 0.0
        if "width" in s:
            sw = self._parse_finite_num(s["width"], "width")
            if sw <= 0.0:
                raise ValueError(f"non-positive width: {sw!r}")
            w_pt = sw * k
            if not math.isfinite(w_pt):
                raise ValueError(f"non-finite width_pt: {w_pt!r}")
        h_pt = 0.0
        if "height" in s:
            sh = self._parse_finite_num(s["height"], "height")
            if sh <= 0.0:
                raise ValueError(f"non-positive height: {sh!r}")
            h_pt = sh * k
            if not math.isfinite(h_pt):
                raise ValueError(f"non-finite height_pt: {h_pt!r}")
        d_ox: float | None = None
        if "disp_origin_x" in s and s["disp_origin_x"] is not None:
            d_ox = self._parse_finite_num(s["disp_origin_x"], "disp_origin_x")
        d_oy: float | None = None
        if "disp_origin_y" in s and s["disp_origin_y"] is not None:
            d_oy = self._parse_finite_num(s["disp_origin_y"], "disp_origin_y")
        d_w: float | None = None
        if "display_w" in s and s["display_w"] is not None:
            d_w = self._parse_finite_num(s["display_w"], "display_w")
            if d_w <= 0.0:
                raise ValueError(f"non-positive display_w: {d_w!r}")
        d_h: float | None = None
        if "display_h" in s and s["display_h"] is not None:
            d_h = self._parse_finite_num(s["display_h"], "display_h")
            if d_h <= 0.0:
                raise ValueError(f"non-positive display_h: {d_h!r}")
        eff_dox = d_ox if d_ox is not None else ox
        eff_doy = d_oy if d_oy is not None else oy
        if d_w is not None:
            px = max(eff_dox, min(eff_dox + max(0.0, d_w - 0.5), px))
        elif w_pt > 0 and ox + w_pt - 0.5 < px <= ox + w_pt + 0.5:
            px = ox + max(0.0, w_pt - 0.5)
        elif w_pt > 0 and (px < ox - 0.5 or px > ox + w_pt + 0.5):
            self._last_act_coord_clamped = True
        if d_h is not None:
            py = max(eff_doy, min(eff_doy + max(0.0, d_h - 0.5), py))
        elif h_pt > 0 and oy + h_pt - 0.5 < py <= oy + h_pt + 0.5:
            py = oy + max(0.0, h_pt - 0.5)
        elif h_pt > 0 and (py < oy - 0.5 or py > oy + h_pt + 0.5):
            self._last_act_coord_clamped = True
        x11_in_pt = getattr(getattr(self, "hands", None), "input", None)
        if x11_in_pt is not None:
            try:
                xw = float(getattr(x11_in_pt, "w", 0) or 0)
                xh = float(getattr(x11_in_pt, "h", 0) or 0)
                if (xw > 0 and (px_raw < -0.5 or px_raw > xw - 0.5)) or (xh > 0 and (py_raw < -0.5 or py_raw > xh - 0.5)):
                    self._last_act_coord_clamped = True
            except (ValueError, TypeError):
                pass
        if not math.isfinite(px) or not math.isfinite(py):
            raise ValueError(f"non-finite clamped coordinate: ({px!r}, {py!r})")
        if abs(px - px_raw) > 0.5 or abs(py - py_raw) > 0.5:
            self._last_act_coord_clamped = True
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
        max_wait = 0.18 if self.continuous else 0.30
        base_wait = (0.12 if self.continuous else 0.22) if same else 0.0
        wait = min(max_wait, max(base_wait, due * 0.85))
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
            strip_zw = ("\u200b" not in want) and ("\ufeff" not in want)
            want_ends_nl = want.replace("\r\n", "\n").replace("\r", "\n").endswith("\n")

            def _norm_editor_py(raw_s: str) -> str:
                lf = raw_s.replace("\r\n", "\n").replace("\r", "\n")
                if not strip_zw:
                    return lf
                if "\u200b" in lf or "\ufeff" in lf:
                    lf = lf.replace("\u200b", "").replace("\ufeff", "")
                    if not want_ends_nl:
                        lf = lf.rstrip("\n")
                return lf

            norm_want = _norm_editor_py(want)
            norm_now = _norm_editor_py(now)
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
                    norm_before = _norm_editor_py(before_val)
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
        if op.get("op") == "set_value":
            if not r.get("verified", False):
                return f"set_value unverified; field currently contains '{str(r.get('value') or '')[:60]}'", True
            return f"Set value; field now contains '{str(r.get('value') or '')[:60]}'", False
        if op.get("op") in ("click", "press", "double") and r.get("focused_input") is True:
            self.faint = False
            return "Focused input field", False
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
                if e and e.get("x") is not None and e.get("y") is not None:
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
        start_news = int(getattr(self, "news", 0))
        start_request = str(getattr(self, "request", ""))

        def _preempted() -> bool:
            if getattr(self, "_gen", 0) != gen0:
                return True
            if origin_turn is not None and getattr(self, "turn", None) != origin_turn:
                return True
            if getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False):
                return True
            if int(getattr(self, "news", 0)) != start_news or getattr(self, "_audio_redirect", False) or str(getattr(self, "request", "")) != start_request:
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
        self._last_act_dispatched = False
        gate = getattr(self, "_audio_gate", None)
        if gate is not None and not gate.is_set():
            await gate.wait()
        if _preempted():
            return False, "Stopped", False
        # Target the exact window PID the planner just observed; never inherit stale `work_pid`
        # when `self.obs` explicitly names another app without a PID (`obs = {"app": "Alpha"}`)!
        obs_p0 = self.obs if isinstance(self.obs, dict) else {}
        if "pid" in obs_p0:
            target_pid = int(obs_p0.get("pid") or 0)
        elif "app" in obs_p0:
            target_pid = 0
        else:
            target_pid = int(self.work_pid or 0)
        target_app = str(obs_p0.get("app") or "").strip().lower()
        target_win = str(obs_p0.get("window") or "").strip().lower()
        if (
            op["op"] in (
                "type", "set_value", "key", "paste_image",
                "press", "click", "double", "right", "hover", "scroll", "drag", "select",
            )
            or (op["op"] == "hold" and op.get("keys"))
        ) and target_pid:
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
                remaining = confirm_s
                while remaining > 0.0:
                    if _preempted():
                        return False, "Stopped", False
                    if gate is not None and not gate.is_set():
                        while not gate.is_set():
                            await gate.wait()
                        if _preempted():
                            return False, "Stopped", False
                        continue
                    t_slice = time.perf_counter()
                    await asyncio.sleep(min(0.05, remaining))
                    if _preempted():
                        return False, "Stopped", False
                    # If speech closed the gate DURING this sleep slice, do NOT deduct elapsed time!
                    if gate is not None and not gate.is_set():
                        continue
                    remaining -= max(0.0, time.perf_counter() - t_slice)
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
        act_op = {k: v for k, v in op.items() if k != "name_hint"}
        # Snapshot exact dispatched scope BEFORE awaiting `hands.act` so concurrent observation
        # changes during the await NEVER misattribute paste locks or submit clears!
        obs_p1 = self.obs if isinstance(self.obs, dict) else {}
        if act_op.get("expect_pid"):
            eff_active_pid = int(act_op["expect_pid"])
        elif "pid" in obs_p1:
            eff_active_pid = int(obs_p1.get("pid") or 0)
        elif "app" in obs_p1:
            eff_active_pid = 0
        else:
            eff_active_pid = int(self.work_pid or 0)
        eff_active_app = (
            target_app
            if (target_pid and eff_active_pid == target_pid and target_app)
            else str(obs_p1.get("app") or "").strip().lower()
        )
        self._last_act_scope = (eff_active_pid, eff_active_app)
        self._last_act_window = target_win or str((self.obs or {}).get("window") or "").strip().lower()
        self._last_act_submit_field_id = None
        self._last_act_submit_field_token = None
        self._last_act_emitted_returns = None
        last_target = getattr(self, "_last_type_target", None)
        resolved_paste_e = resolve_scoped_target(
            eff_active_pid,
            eff_active_app,
            getattr(self, "_unverified_paste_by_pid", None),
            getattr(self, "_unverified_paste_by_app", None),
        )
        resolved_vt_e = resolve_scoped_target(
            eff_active_pid,
            eff_active_app,
            getattr(self, "_verified_target_by_pid", None),
            getattr(self, "_verified_target_by_app", None),
        )
        if resolved_paste_e is not None:
            last_target = resolved_paste_e
            self._last_type_target = last_target
        elif resolved_vt_e is not None:
            last_target = resolved_vt_e
            self._last_type_target = last_target
        elif not (
            isinstance(last_target, dict)
            and int(last_target.get("pid") or 0) == eff_active_pid
            and (eff_active_pid > 0 or not eff_active_app or str(last_target.get("app") or "").strip().lower() == eff_active_app)
        ):
            last_target = None
        if "id" in act_op:
            parsed_eid_e, eid_err_e = parse_element_id(act_op.get("id"))
            if eid_err_e or parsed_eid_e is None:
                err_ie = eid_err_e or "invalid element id"
                self.steps.append(f"{label} (failed: {err_ie})")
                self.notes.append(f"{label}: failed, {err_ie}")
                return False, f"failed: {err_ie}", True
            act_op["id"] = parsed_eid_e
        if act_op.get("id") is not None:
            self._last_act_submit_field_id = act_op["id"]
        elif isinstance(last_target, dict) and last_target.get("id") is not None:
            self._last_act_submit_field_id = last_target["id"]
        if isinstance(last_target, dict) and isinstance(last_target.get("field_token"), int):
            self._last_act_submit_field_token = last_target["field_token"]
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
        if op["op"] in ("type", "set_value") and act_op.get("id") is not None:
            obs_elems_ro = ((getattr(self, "obs", None) or {}).get("elements") or ())
            ro_el = next(
                (e for e in obs_elems_ro if isinstance(e, dict) and e.get("id") == act_op.get("id")),
                None,
            )
            if isinstance(ro_el, dict):
                ro_state = str(ro_el.get("state") or "").lower()
                if "readonly" in ro_state or "disabled" in ro_state:
                    ref_ro = "refused: target field is read-only or disabled; do not modify protected reference fields"
                    self.steps.append(f"{label} (failed: {ref_ro})")
                    self.notes.append(f"{label}: failed, {ref_ro}")
                    return False, f"failed: {ref_ro}", True
        if op["op"] in ("click", "press", "double") and not irreversible:
            sg_btn = getattr(self, "semantic_gate", None)
            req_btn = str(getattr(self, "request", "") or "").strip()
            has_edited_fields = any(
                str(s).startswith(("Type ", "Set "))
                for s in (getattr(self, "steps", ()) or ())
            )
            obs_elems_btn = ((getattr(self, "obs", None) or {}).get("elements") or ())
            has_form_inputs = has_edited_fields or any(
                isinstance(e, dict)
                and str(e.get("role") or "").strip().lower() in ("textfield", "textarea", "combobox", "axtextfield", "axtextarea", "axcombobox")
                for e in obs_elems_btn
            )
            if has_form_inputs and req_btn and sg_btn is not None and callable(getattr(sg_btn, "check_button_authorized", None)):
                btn_el = None
                if act_op.get("id") is not None:
                    btn_el = next(
                        (
                            e for e in obs_elems_btn
                            if isinstance(e, dict) and e.get("id") == act_op.get("id")
                        ),
                        None,
                    )
                elif act_op.get("x") is not None and act_op.get("y") is not None:
                    try:
                        cx_b, cy_b = float(act_op["x"]), float(act_op["y"])
                        for e in obs_elems_btn:
                            if not isinstance(e, dict) or e.get("off"):
                                continue
                            if str(e.get("role") or "").strip().lower() not in ("button", "axbutton", "pushbutton"):
                                continue
                            ex, ey = float(e.get("x", -1e9)), float(e.get("y", -1e9))
                            ew, eh = max(24.0, float(e.get("w", 0))), max(18.0, float(e.get("h", 0)))
                            if abs(cx_b - ex) <= ew * 0.55 and abs(cy_b - ey) <= eh * 0.55:
                                btn_el = e
                                break
                    except (TypeError, ValueError):
                        btn_el = None
                if isinstance(btn_el, dict):
                    b_role = str(btn_el.get("role") or "").strip().lower()
                    b_name = str(btn_el.get("name") or "").strip()
                    if b_role in ("button", "axbutton", "pushbutton") and b_name:
                        past_reqs = "\n".join(
                            f"- {p.get('request', '')}" for p in (getattr(self, "past", None) or ())[-6:]
                        )
                        try:
                            btn_ok, btn_why = await sg_btn.check_button_authorized(
                                req_btn,
                                b_name,
                                str((getattr(self, "obs", None) or {}).get("app") or ""),
                                edited_fields=has_edited_fields,
                                recent_requests=past_reqs,
                            )
                        except TypeError:
                            btn_ok, btn_why = await sg_btn.check_button_authorized(
                                req_btn,
                                b_name,
                                str((getattr(self, "obs", None) or {}).get("app") or ""),
                                edited_fields=has_edited_fields,
                            )
                        if not btn_ok:
                            ref_msg = f"refused: unsolicited submit/commit — {btn_why or 'user did not request submitting or finalizing'}"
                            self.steps.append(f"{label} (failed: {ref_msg})")
                            self.notes.append(f"{label}: failed, {ref_msg}")
                            return False, f"failed: {ref_msg}", True
        if op["op"] == "key":
            raw_ck_p = str(act_op.get("combo") or "")
            if has_disallowed_key_whitespace(raw_ck_p):
                err_ck = f"invalid key combo: {raw_ck_p!r}"
                self.steps.append(f"{label} (failed: {err_ck})")
                self.notes.append(f"{label}: failed, {err_ck}")
                return False, f"failed: {err_ck}", True
            if is_quit_combo(raw_ck_p.strip(" \t")) or key_triggers_quit_with_held(raw_ck_p.strip(" \t"), getattr(self, "_held_keys", ())):
                err_qk = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                self.steps.append(f"{label} (failed: {err_qk})")
                self.notes.append(f"{label}: failed, {err_qk}")
                return False, f"failed: {err_qk}", True
        if op["op"] == "hold" and is_quit_hold(act_op.get("keys") or [], getattr(self, "_held_keys", ())):
            err_qh = "refused: cmd+q is blocked; use cmd+w to close window/tab"
            self.steps.append(f"{label} (failed: {err_qh})")
            self.notes.append(f"{label}: failed, {err_qh}")
            return False, f"failed: {err_qh}", True
        if op["op"] == "type" and text_triggers_quit_with_held(type_text, getattr(self, "_held_keys", ())):
            err_qt = "refused: cmd+q is blocked; use cmd+w to close window/tab"
            self.steps.append(f"{label} (failed: {err_qt})")
            self.notes.append(f"{label}: failed, {err_qt}")
            return False, f"failed: {err_qt}", True
        is_submit = (
            op["op"] == "key" and is_submit_combo(str(act_op.get("combo") or ""))
        ) or is_bare_enter_type
        if (is_submit or (op["op"] == "type" and (type_enter or "\n" in type_text or "\r" in type_text))) and has_ambiguous_scope_guard(
            eff_active_pid,
            eff_active_app,
            getattr(self, "_unverified_paste_by_pid", None),
            getattr(self, "_unverified_paste_by_app", None),
            getattr(self, "_verified_target_by_pid", None),
            getattr(self, "_verified_target_by_app", None),
        ):
            msg_amb = "refused: cannot verify frontmost application before guarded submission"
            self.steps.append(f"{label} (failed: {msg_amb})")
            self.notes.append(f"{label}: failed, {msg_amb}")
            return False, f"failed: {msg_amb}", True
        ledger_pre = getattr(self, "_edit_ledger", None)
        obs_editable_ids = editable_element_ids(getattr(self, "obs", None))
        req_text = getattr(self, "request", None)
        self._focus_slot, self._focus_gen = obs_focus_slot(
            getattr(self, "obs", None),
            getattr(self, "_focus_slot", ("init", 0)),
            int(getattr(self, "_focus_gen", 0)),
        )
        if is_submit and ledger_pre is not None:
            sub_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
            if ledger_pre.has_unresolved_for_slot(sub_slot):
                msg = "target field does not yet match all required edits in order"
                self.steps.append(f"{label} (failed: {msg})")
                self.notes.append(f"{label}: failed, {msg}")
                return False, f"failed: {msg}", True
            act_op.update(ledger_pre.native_submit_guards(slot=sub_slot, is_inline=False, task_text=req_text))
        if op["op"] == "type" and type_enter and (type_replace or type_text) and ledger_pre is not None:
            pre_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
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
            pre_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"]) if act_op.get("id") is not None else getattr(self, "_focus_slot", ("init", 0))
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
        if (
            op["op"] == "type"
            and text_triggers_paste_with_held(type_text, getattr(self, "_held_keys", ()))
            and (type_enter or "\n" in type_text or "\r" in type_text)
        ):
            err_hp_e = "cannot verify clipboard paste triggered while modifier is held before Enter"
            self.steps.append(f"{label} (failed: {err_hp_e})")
            self.notes.append(f"{label}: failed, {err_hp_e}")
            return False, f"failed: {err_hp_e}", True
        # Any `type` containing `\n` or `\r` over an active unverified paste lock MUST be rejected
        # even when `enter=False`, because keystroke backends emit Return for `\n`!
        if (
            op["op"] == "type"
            and ("\n" in type_text or "\r" in type_text)
            and isinstance(last_target, dict)
            and last_target.get("unverified")
            and (
                last_target.get("id") is None
                or act_op.get("id") is None
                or last_target.get("id") == act_op.get("id")
            )
        ):
            err_nl_unv = "cannot verify text containing newline while clipboard paste is unverified; replace without newline or verify first"
            self.steps.append(f"{label} (failed: {err_nl_unv})")
            self.notes.append(f"{label}: failed, {err_nl_unv}")
            return False, f"failed: {err_nl_unv}", True
        # Inline append + Enter (`replace=False, enter=True`) must NOT submit over an
        # existing unverified paste/type lock on the same or unscoped field!
        if (
            op["op"] == "type"
            and type_enter
            and (not type_replace)
            and type_text
            and isinstance(last_target, dict)
            and last_target.get("unverified")
            and (
                last_target.get("id") is None
                or act_op.get("id") is None
                or last_target.get("id") == act_op.get("id")
            )
        ):
            msg = str(
                last_target.get("reason")
                or "prior paste on this field is unverified; replace or verify full content before pressing Enter"
            )
            self.steps.append(f"{label} (failed: {msg})")
            self.notes.append(f"{label}: failed, {msg}")
            return False, f"failed: {msg}", True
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
        split_replace_enter = (
            op["op"] == "type"
            and type_enter
            and type_replace
            and isinstance(last_target, dict)
            and bool(last_target.get("unverified"))
        )
        if split_replace_enter:
            # Never dispatch Return (or embedded newline keystrokes) inline over an unverified paste
            # lock before replacement is explicitly verified!
            if "\n" in type_text or "\r" in type_text:
                err_nl = "cannot verify replacement containing newline before Enter; replace without newline or verify first"
                self.steps.append(f"{label} (failed: {err_nl})")
                self.notes.append(f"{label}: failed, {err_nl}")
                return False, f"failed: {err_nl}", True
            self._last_act_dispatched = True
            r_rep = await self.hands.act({**act_op, "enter": False})
            if _preempted():
                return False, "Stopped", False
            if not r_rep.get("ok") or r_rep.get("verified") is not True:
                err_unv_rep = str(r_rep.get("error") or "replacement text was not verified before Enter; blocked submission")
                eff_pid = int(act_op.get("expect_pid") or (self.obs or {}).get("pid") or self.work_pid or 0)
                self._last_type_target = {
                    "id": act_op.get("id"),
                    "pid": eff_pid,
                    "unverified": True,
                    "reason": err_unv_rep,
                }
                self.steps.append(f"{label} (failed: {err_unv_rep})")
                self.notes.append(f"{label}: failed, {err_unv_rep}")
                return False, f"failed: {err_unv_rep}", True
            # Re-gate `_audio_gate` and preemption right BEFORE dispatching the split Return so a
            # STOP/speech arriving while replacement was in flight blocks submission cleanly!
            while gate is not None and not gate.is_set():
                await gate.wait()
            if _preempted():
                return False, "Stopped", False
            ret_op: dict[str, Any] = {"op": "key", "combo": "return", "expect_focused_type": True}
            if act_op.get("expect_pid"):
                ret_op["expect_pid"] = act_op["expect_pid"]
            if act_op.get("id") is not None:
                ret_op["expect_focus_id"] = act_op["id"]
            if isinstance(r_rep.get("value"), str) and not r_rep.get("secure"):
                ret_op["expect_focus_value"] = r_rep["value"]
                if r_rep.get("truncated"):
                    ret_op["expect_focus_truncated"] = True
            r_ret = await self.hands.act(ret_op)
            if _preempted():
                return False, "Stopped", False
            ret_ok_ex = isinstance(r_ret, dict) and bool(r_ret.get("ok"))
            if ret_ok_ex and "executed" in r_ret:
                ret_ex_n = r_ret.get("executed")
                if type(ret_ex_n) is not int or ret_ex_n != 1:
                    ret_ok_ex = False
                    r_ret = {**r_ret, "ok": False, "error": f"incomplete guarded Enter execution: executed {ret_ex_n!r} of 1"}
            if not ret_ok_ex:
                r = {**r_rep, "ok": False, "error": str((r_ret or {}).get("error") or "guarded Enter failed after replacement")}
            else:
                r = r_rep
        else:
            prev_held_ex = set(getattr(self, "_held_keys", ()) or ())
            self._last_act_dispatched = True
            try:
                r = await self.hands.act(act_op)
            except BaseException:
                op_k_ex = str(act_op.get("op") or "")
                is_paste_ex = (
                    (op_k_ex == "key" and is_paste_with_held(str(act_op.get("combo") or ""), prev_held_ex))
                    or (op_k_ex == "hold" and is_paste_hold(act_op.get("keys") or [], prev_held_ex))
                    or (op_k_ex == "type" and (bool(type_text) or text_triggers_paste_with_held(type_text, prev_held_ex)))
                )
                if is_paste_ex:
                    if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                        self._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                        self._unverified_paste_by_app = {}
                    self._last_type_target = record_scoped_target(
                        eff_active_pid,
                        eff_active_app,
                        {
                            "id": act_op.get("id"),
                            "unverified": True,
                            "reason": "cannot verify clipboard paste after interrupted or failed transport before Enter",
                        },
                        self._unverified_paste_by_pid,
                        self._unverified_paste_by_app,
                    )
                    clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
                if op_k_ex == "hold" and act_op.get("keys"):
                    if not isinstance(getattr(self, "_held_keys", None), set):
                        self._held_keys = set()
                    self._held_keys |= {str(k).strip().lower() for k in (act_op.get("keys") or []) if str(k).strip()}
                raise
        # Never let a delayed receipt from a preempted/cancelled Task A mutate Task B's held drag,
        # step log, obs, or focus state!
        if _preempted():
            return False, "Stopped", False
        if isinstance(r, dict) and r.get("ok"):
            if op["op"] == "key" and "executed" in r:
                req_t_ex = act_op.get("times", 1)
                req_t_ex_i = req_t_ex if (isinstance(req_t_ex, int) and not isinstance(req_t_ex, bool) and req_t_ex >= 1) else 1
                exec_n_ex = r.get("executed")
                if type(exec_n_ex) is not int or exec_n_ex != req_t_ex_i:
                    r = {
                        **r,
                        "ok": False,
                        "error": f"contradictory key execution: executed {exec_n_ex!r} of {req_t_ex_i}",
                        "uncertain_execution": True,
                    }
            elif op["op"] == "hold" and "held" in r:
                want_h_ex = {str(k).strip().lower() for k in (act_op.get("keys") or []) if str(k).strip()}
                raw_h_ex = r.get("held")
                if (
                    not isinstance(raw_h_ex, list)
                    or not all(isinstance(x, str) for x in raw_h_ex)
                    or {x.strip().lower() for x in raw_h_ex if x.strip()} != want_h_ex
                ):
                    r = {
                        **r,
                        "ok": False,
                        "error": f"contradictory hold receipt: requested {sorted(want_h_ex)!r}, got {raw_h_ex!r}",
                        "uncertain_execution": True,
                    }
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
                self._last_act_emitted_returns = (
                    r["emitted_returns"]
                    if isinstance(r.get("emitted_returns"), int) and not isinstance(r.get("emitted_returns"), bool)
                    else None
                )
        if op["op"] == "type":
            if r.get("ok") and act_op.get("id") is not None:
                self._focus_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"])
            is_noop_type = (not type_text) and (not type_replace) and (not type_enter)
            if is_noop_type:
                # A pure no-op type (empty text, no replace, no enter) never alters field state or
                # unlocks an existing focus/verification guard.
                pass
            elif is_bare_enter_type:
                if r.get("ok"):
                    self._last_type_target = None
                    clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_unverified_paste_by_pid", None), getattr(self, "_unverified_paste_by_app", None))
                    clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
            elif r.get("ok") and not type_enter:
                eff_pid = eff_active_pid
                if text_triggers_paste_with_held(type_text, getattr(self, "_held_keys", ())):
                    if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                        self._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                        self._unverified_paste_by_app = {}
                    self._last_type_target = record_scoped_target(
                        eff_pid,
                        eff_active_app,
                        {
                            "id": act_op.get("id"),
                            "unverified": True,
                            "reason": "cannot verify clipboard paste triggered while modifier is held before Enter",
                        },
                        self._unverified_paste_by_pid,
                        self._unverified_paste_by_app,
                    )
                    clear_scoped_target(eff_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
                else:
                    paste_unverified = bool((type_replace or type_text) and not r.get("verified"))
                    prev_t = last_target
                    prev_unv = (
                        isinstance(prev_t, dict)
                        and bool(prev_t.get("unverified"))
                        and (not type_replace)
                        and (
                            prev_t.get("id") is None
                            or act_op.get("id") is None
                            or prev_t.get("id") == act_op.get("id")
                        )
                    )
                    eff_unv = paste_unverified or prev_unv
                    self._last_type_target = {
                        "id": act_op.get("id"),
                        "pid": eff_pid,
                        "app": eff_active_app,
                        "field_token": r.get("field_token") if isinstance(r.get("field_token"), int) else None,
                        "focus_lost": (r.get("focused") is False),
                        "unverified": eff_unv,
                        "value": None if eff_unv else (r.get("value") if isinstance(r.get("value"), str) else None),
                        "truncated": bool(r.get("truncated")),
                        "secure": bool(r.get("secure")),
                        **(
                            {"reason": str(prev_t.get("reason") or "prior paste on this field is unverified; verify full content before Enter")}
                            if (prev_unv and not paste_unverified)
                            else (
                                {"reason": "cannot verify entered text before Enter (field value unreadable)"}
                                if (paste_unverified and r.get("value") is None)
                                else {}
                            )
                        ),
                    }
                    if eff_unv:
                        if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                            self._unverified_paste_by_pid = {}
                        if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                            self._unverified_paste_by_app = {}
                        record_scoped_target(eff_pid, eff_active_app, self._last_type_target, self._unverified_paste_by_pid, self._unverified_paste_by_app)
                        clear_scoped_target(eff_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
                    elif type_replace:
                        clear_scoped_target(eff_pid, eff_active_app, getattr(self, "_unverified_paste_by_pid", None), getattr(self, "_unverified_paste_by_app", None))
                    if not eff_unv and isinstance(self._last_type_target.get("value"), str):
                        if not isinstance(getattr(self, "_verified_target_by_pid", None), dict):
                            self._verified_target_by_pid = {}
                        if not isinstance(getattr(self, "_verified_target_by_app", None), dict):
                            self._verified_target_by_app = {}
                        record_scoped_target(eff_pid, eff_active_app, self._last_type_target, self._verified_target_by_pid, self._verified_target_by_app)
            elif not r.get("ok"):
                # A rejected inline Enter or failed type MUST retain a fail-closed guard so a
                # subsequent bare Return retry without refocusing can never submit another field.
                # However, a clean pre-mutation rejection (focus/refusal/stale before any paste)
                # MUST NOT fabricate an unverified clipboard-paste lock that blocks future fresh types!
                err_s = str(r.get("error") or "typing did not complete safely; refocus before pressing Enter")
                err_low_f = err_s.lower()
                focus_only_fail = (
                    "keyboard focus left" in err_low_f
                    and isinstance(r.get("value"), str)
                )
                pre_mutation_reject = (
                    not r.get("pasted")
                    and not r.get("uncertain_execution")
                    and not isinstance(r.get("value"), str)
                    and err_low_f.startswith((
                        "refused:", "stale:", "keyboard focus left",
                        "keyboard focus did not land", "no element", "aborted",
                    ))
                )
                prev_unv_lock = isinstance(last_target, dict) and bool(last_target.get("unverified"))
                eff_pid_f = eff_active_pid
                self._last_type_target = {
                    "id": act_op.get("id"),
                    "pid": eff_pid_f,
                    "app": eff_active_app,
                    "field_token": r.get("field_token") if isinstance(r.get("field_token"), int) else None,
                    "focus_lost": True,
                    "unverified": (prev_unv_lock if pre_mutation_reject else (not focus_only_fail)),
                    "value": r.get("value") if focus_only_fail else None,
                    "truncated": bool(r.get("truncated")) if focus_only_fail else False,
                    "secure": bool(r.get("secure")),
                    "reason": err_s,
                }
                if r.get("uncertain_execution") or r.get("pasted"):
                    if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                        self._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                        self._unverified_paste_by_app = {}
                    record_scoped_target(eff_pid_f, eff_active_app, self._last_type_target, self._unverified_paste_by_pid, self._unverified_paste_by_app)
                    clear_scoped_target(eff_pid_f, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
            else:
                self._last_type_target = None
                clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_unverified_paste_by_pid", None), getattr(self, "_unverified_paste_by_app", None))
                clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
        elif op["op"] == "hold":
            if r.get("ok") or r.get("uncertain_execution"):
                prev_h_e = set(getattr(self, "_held_keys", ()))
                new_h_e = [str(k).strip().lower() for k in (act_op.get("keys") or []) if str(k).strip()]
                if r.get("ok"):
                    self._held_keys = set(new_h_e)
                else:
                    self._held_keys = prev_h_e | set(new_h_e)
                self._held_gen = int(getattr(self, "_held_gen", 0)) + 1
                if hasattr(self, "_s1_hold_gen"):
                    self._s1_hold_gen = int(getattr(self, "_s1_hold_gen", 0)) + 1
                if is_paste_hold(new_h_e, prev_h_e):
                    if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                        self._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                        self._unverified_paste_by_app = {}
                    self._last_type_target = record_scoped_target(
                        eff_active_pid,
                        eff_active_app,
                        {
                            "id": None,
                            "unverified": True,
                            "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                        },
                        self._unverified_paste_by_pid,
                        self._unverified_paste_by_app,
                    )
                    clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
        elif op["op"] == "key":
            # Only a SUCCEEDING submit key clears the pending type guard; navigation/non-submit keys
            # (e.g. Left arrow) and rejected submits never drop field ownership or fail-closed locks.
            # Direct clipboard paste shortcuts (`cmd+v`, `command+v`, `ctrl+v`) OR held-modifier + `v`
            # (including partial `executed > 0` OR uncertain lost-ACK execution!) ALWAYS mark paste unverified!
            eff_pid_k = eff_active_pid
            if is_submit and r.get("ok"):
                self._last_type_target = None
                clear_scoped_target(eff_pid_k, eff_active_app, getattr(self, "_unverified_paste_by_pid", None), getattr(self, "_unverified_paste_by_app", None))
                clear_scoped_target(eff_pid_k, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
            elif (
                r.get("ok")
                or (type(r.get("executed")) is int and r["executed"] > 0)
                or ("executed" in r and type(r.get("executed")) is not int and r.get("executed") is not None)
                or bool(r.get("uncertain_execution"))
            ) and is_paste_with_held(str(act_op.get("combo") or ""), (prev_held_ex if "prev_held_ex" in locals() else getattr(self, "_held_keys", ()))):
                if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                    self._unverified_paste_by_pid = {}
                if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                    self._unverified_paste_by_app = {}
                self._last_type_target = record_scoped_target(
                    eff_pid_k,
                    eff_active_app,
                    {
                        "id": None,
                        "unverified": True,
                        "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                    },
                    self._unverified_paste_by_pid,
                    self._unverified_paste_by_app,
                )
                clear_scoped_target(eff_pid_k, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
            if r.get("ok"):
                kparts = [p.strip().lower() for p in str(act_op.get("combo") or "").split("+") if p.strip()]
                if any(p in ("tab", "escape", "esc", "f6") for p in kparts):
                    self._focus_gen = int(getattr(self, "_focus_gen", 0)) + 1
                    self._focus_slot, self._focus_gen = obs_focus_slot(
                        getattr(self, "obs", None),
                        ("moved", self._focus_gen),
                        self._focus_gen,
                    )
        elif op["op"] == "set_value":
            eff_pid_sv = eff_active_pid
            if r.get("ok") and r.get("verified", False):
                if act_op.get("id") is not None:
                    self._focus_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"])
                sv_verified_val = r.get("value") if isinstance(r.get("value"), str) else str(act_op.get("value") or "")
                self._last_act_verified_value = sv_verified_val
                self._last_act_full_replace_verified = True
                # Bind `_last_type_target` to the verified written field so a subsequent Return
                # enforces ownership on THAT field (never silently submitting an unrelated focused field!).
                if not isinstance(getattr(self, "_verified_target_by_pid", None), dict):
                    self._verified_target_by_pid = {}
                if not isinstance(getattr(self, "_verified_target_by_app", None), dict):
                    self._verified_target_by_app = {}
                self._last_type_target = record_scoped_target(
                    eff_pid_sv,
                    eff_active_app,
                    {
                        "id": act_op.get("id"),
                        "value": sv_verified_val,
                        "verified": True,
                    },
                    self._verified_target_by_pid,
                    self._verified_target_by_app,
                )
                clear_scoped_target(eff_pid_sv, eff_active_app, getattr(self, "_unverified_paste_by_pid", None), getattr(self, "_unverified_paste_by_app", None))
            else:
                self._last_type_target = {
                    "id": act_op.get("id"),
                    "pid": eff_pid_sv,
                    "app": eff_active_app,
                    "unverified": True,
                    "reason": str(r.get("error") or "set_value failed or unverified"),
                }
        elif r.get("ok") and op["op"] not in ("hover", "mark", "capture_window", "scroll", "release", "hold", "list_windows", "read_app", "find_files", "read_file", "clipboard", "paste_image"):
            if op["op"] in ("click", "double", "right", "press", "select"):
                if act_op.get("id") is not None:
                    self._focus_slot = obs_slot_id(getattr(self, "obs", None), act_op["id"])
                elif act_op.get("x") is not None and act_op.get("y") is not None:
                    self._focus_slot = obs_slot_xy(getattr(self, "obs", None), act_op["x"], act_op["y"])
                else:
                    self._focus_gen = int(getattr(self, "_focus_gen", 0)) + 1
                    self._focus_slot = ("moved", self._focus_gen)
            # Refocus clicks restore focus (`focus_lost=False`), rebind a confirmed ID when
            # initial typing had no ID, preserve verified expected content, and never clear an
            # unverified paste lock.
            cur_target = last_target
            if op["op"] in ("click", "double", "right", "press", "select") and isinstance(cur_target, dict):
                if cur_target.get("unverified"):
                    pass
                elif isinstance(cur_target.get("value"), str) and (
                    act_op.get("id") is None
                    or cur_target.get("id") is None
                    or act_op.get("id") == cur_target.get("id")
                ):
                    rebound_id = act_op.get("id") if (cur_target.get("id") is None and act_op.get("id") is not None) else cur_target.get("id")
                    if not isinstance(getattr(self, "_verified_target_by_pid", None), dict):
                        self._verified_target_by_pid = {}
                    if not isinstance(getattr(self, "_verified_target_by_app", None), dict):
                        self._verified_target_by_app = {}
                    self._last_type_target = record_scoped_target(
                        eff_active_pid,
                        eff_active_app,
                        {**cur_target, "id": rebound_id, "focus_lost": False},
                        self._verified_target_by_pid,
                        self._verified_target_by_app,
                    )
                else:
                    self._last_type_target = None
                    clear_scoped_target(eff_active_pid, eff_active_app, getattr(self, "_verified_target_by_pid", None), getattr(self, "_verified_target_by_app", None))
            elif op["op"] in ("open", "url", "open_path", "focus_window"):
                # Preserve per-PID and PID-0/unbound paste locks & verified targets across A -> B -> A app switches!
                if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                    self._unverified_paste_by_pid = {}
                if not isinstance(getattr(self, "_verified_target_by_pid", None), dict):
                    self._verified_target_by_pid = {}
                if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                    self._unverified_paste_by_app = {}
                if not isinstance(getattr(self, "_verified_target_by_app", None), dict):
                    self._verified_target_by_app = {}
                new_pid = int(r.get("pid") or 0)
                if isinstance(cur_target, dict):
                    old_pid = int(cur_target.get("pid") or 0)
                    old_app = str(cur_target.get("app") or "").strip().lower()
                    if cur_target.get("unverified"):
                        record_scoped_target(old_pid, old_app, cur_target, self._unverified_paste_by_pid, self._unverified_paste_by_app)
                    elif isinstance(cur_target.get("value"), str):
                        record_scoped_target(old_pid, old_app, cur_target, self._verified_target_by_pid, self._verified_target_by_app)
                if new_pid > 0:
                    if new_pid in self._unverified_paste_by_pid:
                        self._last_type_target = self._unverified_paste_by_pid[new_pid]
                    elif new_pid in self._verified_target_by_pid:
                        self._last_type_target = self._verified_target_by_pid[new_pid]
                    elif isinstance(cur_target, dict) and int(cur_target.get("pid") or 0) == new_pid:
                        self._last_type_target = cur_target
                    else:
                        self._last_type_target = None
                elif isinstance(cur_target, dict) and cur_target.get("unverified") and int(cur_target.get("pid") or 0) == 0:
                    self._last_type_target = cur_target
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
        elif op["op"] == "drag" and (r.get("held") or r.get("mouse_down") is True or (bool(op.get("hold")) and r.get("uncertain_execution"))):
            if not _preempted():
                end_pt = r.get("last_pt") if (isinstance(r.get("last_pt"), list) and len(r["last_pt"]) == 2) else (op["path"][-1] if op.get("path") else [0.0, 0.0])
                self.held = {"at": list(end_pt)}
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
        if ok and op["op"] in ("open", "url", "open_path", "focus_window"):
            new_pid = int(r.get("pid") or 0)
            self.work_pid = new_pid
            # Update observed PID AND replace app/window cleanly so reopening the previous app
            # NEVER falsely reports "already frontmost" against the newly opened browser/app PID!
            if isinstance(self.obs, dict):
                self.obs = {
                    **self.obs,
                    "pid": new_pid,
                    "app": str(r.get("app") or op.get("app") or ""),
                    "window": "",
                }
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
            settled = await self._settle(0.15 if self.continuous else 0.24)
        elif op["op"] == "scroll":
            settled = await self._settle(0.15 if self.continuous else 0.24, close=True)
        elif op["op"] not in ("type", "mark", "capture_window", "capture_screen", "key", "clipboard", "set_value", "list_windows", "read_app"):
            settled = await self._settle(0.08 if self.continuous else 0.12)
        self.faint = False
        after_grid = settled
        if before and op["op"] in ("click", "press", "double", "right", "scroll") and r.get("focused_input") is not True:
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

    def _is_remote_hands(self) -> bool:
        """True when acting against a remote VM target distinct from the local host running Python."""
        return bool(
            getattr(self.hands, "is_remote", False)
            or type(self.hands).__name__ == "MacOSVMHands"
        )

    async def _confirm_and_gate(
        self,
        *,
        exec_gen: int,
        exec_lease: tuple[str, int] | None,
        label: str,
        risky_reason: str = "",
        expected_news: int | None = None,
        expected_request: str | None = None,
    ) -> bool:
        """Enforce speech gate, generation/lease checks, and pause-preserving irreversible confirmation."""
        arbiter = getattr(self, "arbiter", None)
        gate = getattr(self, "_audio_gate", None)
        start_news = int(getattr(self, "news", 0)) if expected_news is None else int(expected_news)
        start_request = str(getattr(self, "request", "")) if expected_request is None else str(expected_request)

        def _stopped() -> bool:
            if getattr(self, "_gen", 0) != exec_gen or (getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False)):
                return True
            if int(getattr(self, "news", 0)) != start_news or getattr(self, "_audio_redirect", False) or str(getattr(self, "request", "")) != start_request:
                return True
            if arbiter is not None and exec_lease is not None and not arbiter.valid(exec_lease[0], exec_lease[1]):
                return True
            return False

        while gate is not None and not gate.is_set():
            await gate.wait()
        if _stopped():
            return False
        confirm_s = float(self.rt.get("confirm_s", 1.2))
        if risky_reason and confirm_s > 0:
            self.did_risky = True
            self.log(f"realtime: pausing {confirm_s:.1f}s before {risky_reason}")
            await self.hands.status("acting", f"About to {risky_reason} - press Esc twice to cancel", self.steps + [label])
            remaining = confirm_s
            while remaining > 0.0:
                if _stopped():
                    return False
                if gate is not None and not gate.is_set():
                    while not gate.is_set():
                        await gate.wait()
                    if _stopped():
                        return False
                    continue
                t_slice = time.perf_counter()
                await asyncio.sleep(min(0.05, remaining))
                if _stopped():
                    return False
                # Never allow confirmation time to expire while speech closed the gate during sleep!
                if gate is not None and not gate.is_set():
                    continue
                remaining -= max(0.0, time.perf_counter() - t_slice)
        while gate is not None and not gate.is_set():
            await gate.wait()
        return not _stopped()

    async def _drive_act(self, act: dict) -> tuple[str, str, bool]:
        """Dispatch one structured driver action and return `(label, note, had_no_effect)`."""
        exec_gen = getattr(self, "_gen", 0)
        exec_lease = getattr(self, "_active_lease", None)
        start_news = int(getattr(self, "news", 0))
        start_request = str(getattr(self, "request", ""))
        if act.get("type") == "drag" and self.held and len(act.get("path") or []) > 1:
            act = {"type": "carry", "now": act["path"][0], "to": act["path"][-1]}
        raw_kind = str(act.get("type") or "").strip().lower()
        # Normalize common model action aliases gracefully instead of failing with unknown action type.
        if raw_kind in ("right", "right_click"):
            act = {**act, "type": "click", "right": True}
        elif raw_kind in ("double", "double_click"):
            act = {**act, "type": "click", "double": True}
        elif raw_kind in ("keypress", "press_key"):
            act = {**act, "type": "key", "combo": act.get("combo") or act.get("key") or "+".join(act.get("keys") or [])}
        elif raw_kind == "paste":
            if "id" in act:
                parsed_p_eid, p_eid_err = parse_element_id(act.get("id"))
                if p_eid_err or parsed_p_eid is None:
                    p_lbl = "Paste + Enter" if _strict_bool(act.get("enter"), False) else "Paste"
                    return p_lbl, f"failed: {p_eid_err or 'invalid element id'}", True
                act = {**act, "id": parsed_p_eid}
            if act.get("text") is not None and str(act.get("text") or "") != "":
                act = {**act, "type": "type", "keystrokes": False}
            else:
                # Clipboard-only paste: confirm upfront BEFORE clicking any target when irreversible,
                # and never dispatch blind Return without verified paste content!
                p_irrev = _strict_bool(act.get("irreversible"), False)
                p_enter = _strict_bool(act.get("enter"), False)
                p_eid = act.get("id")
                try:
                    p_at = self._point({"x": act.get("x"), "y": act.get("y")}) if p_eid is None and ("x" in act or "y" in act) else {}
                    if isinstance(p_at, dict) and "x" in p_at and "y" in p_at:
                        px_r = round(float(p_at["x"]), 2)
                        py_r = round(float(p_at["y"]), 2)
                        self._last_act_screen_xy = (0.0 if px_r == 0.0 else px_r, 0.0 if py_r == 0.0 else py_r)
                except (ValueError, TypeError, OverflowError) as exc_pc:
                    return ("Paste + Enter" if p_enter else "Paste"), f"failed: {exc_pc}", True
                paste_label = "Paste + Enter" if p_enter else "Paste"
                if p_irrev:
                    if not await self._confirm_and_gate(
                        exec_gen=exec_gen,
                        exec_lease=exec_lease,
                        label=paste_label,
                        risky_reason=f"paste into target{' and submit' if p_enter else ''}",
                        expected_news=start_news,
                        expected_request=start_request,
                    ):
                        return paste_label, "Stopped", False
                if p_enter and not self._is_remote_hands():
                    # If clipboard holds plain text, dispatch via verified native `type(enter=True)`
                    # so focus ownership and exact text readback are strictly verified before Enter!
                    clip_r = await self.hands.act({"op": "clipboard", "action": "read"})
                    if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False) or int(getattr(self, "news", 0)) != start_news or str(getattr(self, "request", "")) != start_request:
                        return paste_label, "Stopped", False
                    clip_txt = clip_r.get("text") if (isinstance(clip_r, dict) and clip_r.get("ok") and isinstance(clip_r.get("text"), str)) else ""
                    clip_truncated = bool(clip_r.get("truncated")) if isinstance(clip_r, dict) else False
                    clip_full_len = int(clip_r.get("length") or len(clip_txt)) if isinstance(clip_r, dict) else 0
                    if clip_txt and (not clip_truncated) and clip_full_len == len(clip_txt):
                        type_op = {
                            "op": "type",
                            "text": clip_txt,
                            "keystrokes": False,
                            "enter": True,
                            **({"id": p_eid} if p_eid is not None else p_at),
                        }
                        self._perform_origin = (exec_gen, exec_lease)
                        try:
                            t_ok, t_note, t_dead = await self._perform(type_op, False)
                        finally:
                            self._perform_origin = None
                        return describe(type_op, self.obs), t_note, t_dead or not t_ok
                if p_eid is not None or p_at:
                    click_op = {"op": "click", **({"id": p_eid} if p_eid is not None else p_at)}
                    self._perform_origin = (exec_gen, exec_lease)
                    try:
                        c_ok, c_note, c_dead = await self._perform(click_op, False)
                    finally:
                        self._perform_origin = None
                    if not c_ok or c_dead:
                        return describe(click_op, self.obs), c_note, True
                key_op = {"op": "key", "combo": "cmd+v"}
                self._perform_origin = (exec_gen, exec_lease)
                self._last_act_scope = None
                try:
                    k_ok, k_note, k_dead = await self._perform(key_op, False)
                finally:
                    self._perform_origin = None
                if not k_ok or k_dead:
                    return describe(key_op, self.obs), k_note, True
                # Mark clipboard-only `cmd+v` paste as unverified using the EXACT dispatched scope
                # snapshotted BEFORE `hands.act` (never post-receipt mutated `self.obs`!).
                err_unv = "cannot verify clipboard paste before Enter; inspect screen before submitting"
                disp_p_scope = getattr(self, "_last_act_scope", None)
                if isinstance(disp_p_scope, tuple) and len(disp_p_scope) == 2:
                    paste_pid, paste_app = int(disp_p_scope[0] or 0), str(disp_p_scope[1] or "").strip().lower()
                else:
                    obs_pf = self.obs if isinstance(self.obs, dict) else {}
                    paste_pid = int(obs_pf.get("pid") or 0) if "pid" in obs_pf else (0 if "app" in obs_pf else int(self.work_pid or 0))
                    paste_app = str(obs_pf.get("app") or "").strip().lower()
                if not isinstance(getattr(self, "_unverified_paste_by_pid", None), dict):
                    self._unverified_paste_by_pid = {}
                if not isinstance(getattr(self, "_unverified_paste_by_app", None), dict):
                    self._unverified_paste_by_app = {}
                self._last_type_target = record_scoped_target(
                    paste_pid,
                    paste_app,
                    {"id": p_eid, "unverified": True, "reason": err_unv},
                    self._unverified_paste_by_pid,
                    self._unverified_paste_by_app,
                )
                if p_enter:
                    self.steps.append(f"{paste_label} (failed: {err_unv})")
                    self.notes.append(f"{paste_label}: failed, {err_unv}")
                    return paste_label, f"failed: {err_unv}", True
                return describe(key_op, self.obs), k_note, False
        kind = act.get("type")
        has_id_key = "id" in act
        eid = act.get("id")
        if has_id_key:
            parsed_da_id, da_id_err = parse_element_id(eid)
            if da_id_err or parsed_da_id is None:
                return f"{str(kind or 'Act').capitalize()}", f"failed: {da_id_err or 'invalid element id'}", True
            eid = parsed_da_id
        try:
            if (not has_id_key) and ("x" in act or "y" in act):
                at = self._point({"x": act.get("x"), "y": act.get("y")})
                if "x" in at and "y" in at:
                    ax_r = round(float(at["x"]), 2)
                    ay_r = round(float(at["y"]), 2)
                    self._last_act_screen_xy = (0.0 if ax_r == 0.0 else ax_r, 0.0 if ay_r == 0.0 else ay_r)
            else:
                at = {}
        except (ValueError, TypeError, OverflowError) as exc_pt:
            return f"{str(kind or 'Act').capitalize()}", f"failed: {exc_pt}", True
        tgt = {"id": eid} if has_id_key else at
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
                rx, ry, rw, rh = (self._parse_finite_num(v, "rect") for v in rect)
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
            url_app = str(act.get("app") or "").strip()
            op = {"op": "url", "url": url, **({"app": url_app} if url_app else {})}
            self._perform_origin = (exec_gen, exec_lease)
            try:
                ok, note, dead = await self._perform(op, False)
            finally:
                self._perform_origin = None
            return describe(op, self.obs), note, dead or not ok
        if kind == "open_path":
            path = str(act.get("path") or "")
            if not path or not path.strip():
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
        if kind == "clipboard":
            sub = str(act.get("action") or act.get("op") or act.get("mode") or "read").strip().lower()
            op: dict = {"op": "clipboard", "action": sub}
            label = describe(op, self.obs)
            is_mut_clip = sub in ("set", "write", "copy_file", "file")
            if sub in ("set", "write"):
                if "text" not in act or act.get("text") is None:
                    err = "missing required 'text' field for clipboard set"
                    self.steps.append(f"{label} (failed: {err})")
                    self.notes.append(f"{label}: failed, {err}")
                    return label, f"failed: {err}", True
                op["text"] = str(act["text"])
            elif sub in ("copy_file", "file"):
                cpath = str(act.get("path") or "")
                if not cpath or not cpath.strip():
                    err = "missing required 'path' field for clipboard copy_file"
                    self.steps.append(f"{label} (failed: {err})")
                    self.notes.append(f"{label}: failed, {err}")
                    return label, f"failed: {err}", True
                op["path"] = cpath
            label = describe(op, self.obs)
            if is_mut_clip:
                risky_c = f"clipboard {sub}" if _strict_bool(act.get("irreversible"), False) else ""
                if not await self._confirm_and_gate(
                    exec_gen=exec_gen,
                    exec_lease=exec_lease,
                    label=label,
                    risky_reason=risky_c,
                    expected_news=start_news,
                    expected_request=start_request,
                ):
                    return label, "Stopped", False
            r = await self.hands.act(op)
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not r.get("ok"):
                err = str(r.get("error") or "clipboard failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            if sub in ("read", "get"):
                txt = str(r.get("text") or "")
                note = f"Clipboard ({r.get('length', len(txt))} chars):\n{txt[:2500]}" if txt else "Clipboard is empty"
            elif sub in ("copy_file", "file"):
                note = f"Copied file to clipboard: {r.get('path')}; focus target chat/app and send {{\"type\": \"key\", \"combo\": \"cmd+v\"}} to paste directly"
            else:
                note = f"Copied {r.get('length', 0)} chars to clipboard; send {{\"type\": \"key\", \"combo\": \"cmd+v\"}} to paste"
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "set_value":
            if ("value" not in act or act.get("value") is None) and ("text" not in act or act.get("text") is None):
                label = describe({"op": "set_value", **({"id": eid} if eid is not None else {})}, self.obs)
                err = "missing required 'value' field"
                self._last_act_field_token = None
                self._last_type_target = {"id": eid, "unverified": True, "reason": err}
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            val = str(act.get("value") if act.get("value") is not None else act.get("text"))
            op = {"op": "set_value", "value": val, **({"id": eid} if eid is not None else {})}
            self._perform_origin = (exec_gen, exec_lease)
            try:
                ok, note, dead = await self._perform(op, _strict_bool(act.get("irreversible"), False))
            finally:
                self._perform_origin = None
            return describe(op, self.obs), note, dead or not ok
        if kind == "list_windows":
            op = {"op": "list_windows"}
            label = describe(op, self.obs)
            r = await self.hands.act(op)
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not r.get("ok"):
                err = str(r.get("error") or "list_windows failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            wins = r.get("windows") or []
            lines = [
                f"- {'[FRONT] ' if w.get('front') else '[OTHER SPACE] ' if w.get('other_space') else ''}{w.get('app')} (pid={w.get('pid')}): {w.get('title')!r} bounds={w.get('bounds')}"
                for w in wins[:25]
                if isinstance(w, dict)
            ]
            note = f"Open windows ({len(wins)}):\n" + ("\n".join(lines) or "(none)")
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "focus_window":
            op = {
                "op": "focus_window",
                "app": str(act.get("app") or "").strip(),
                "title": str(act.get("title") or "").strip(),
            }
            self._perform_origin = (exec_gen, exec_lease)
            try:
                ok, note, dead = await self._perform(op, False)
            finally:
                self._perform_origin = None
            return describe(op, self.obs), note, dead or not ok
        if kind == "read_app":
            op = {"op": "read_app", "app": str(act.get("app") or "").strip()}
            label = describe(op, self.obs)
            r = await self.hands.act(op)
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not r.get("ok"):
                err = str(r.get("error") or "read_app failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            txt = str(r.get("text") or "").strip()
            note = f"[{r.get('app') or 'app'} via {r.get('source') or 'ax'}]\n{txt[:3500]}" if txt else "No readable text found in app"
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "read_file":
            path = str(act.get("path") or "")
            req_max = max(500, min(12000, int(act.get("max_chars") or 8000)))
            label = describe({"op": "read_file", "path": path}, self.obs)
            if self._is_remote_hands():
                err = "host read_file is unavailable for remote VM/container targets"
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            res = await asyncio.to_thread(
                local_tools.read_local_file,
                path,
                max_chars=req_max,
                sheet=str(act.get("sheet") or ""),
            )
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not res.get("ok"):
                err = str(res.get("error") or "read_file failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            content = str(res.get("content") or "")
            note = f"File {res.get('path')} ({res.get('size_kb', 0)} KB):\n{content[:req_max]}"
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "write_file":
            if not self.system2_cfg.get("allow_shell", False):
                return "Write file", "write_file is disabled in current mode; use GUI actions instead", True
            path = str(act.get("path") or "")
            label = describe({"op": "write_file", "path": path}, self.obs)
            if self._is_remote_hands():
                err = "host write_file is unavailable for remote VM/container targets"
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            if "content" not in act or not isinstance(act.get("content"), str):
                err = "missing required 'content' string (refusing to truncate or coerce)"
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            if "append" in act and not isinstance(act.get("append"), bool):
                err = "invalid 'append' field (must be boolean true or false; refusing to overwrite)"
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            content = act["content"]
            append = bool(act.get("append", False))
            risky_write = f"write file {path}" if _strict_bool(act.get("irreversible"), False) else ""
            if not await self._confirm_and_gate(
                exec_gen=exec_gen,
                exec_lease=exec_lease,
                label=label,
                risky_reason=risky_write,
                expected_news=start_news,
                expected_request=start_request,
            ):
                return label, "Stopped", False
            res = await asyncio.to_thread(local_tools.write_local_file, path, content, append=append)
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not res.get("ok"):
                err = str(res.get("error") or "write_file failed")
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            note = f"Wrote {res.get('bytes', 0)} bytes to {res.get('path')}"
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
        if kind == "browser":
            b_act = str(act.get("action") or "snapshot").strip().lower()
            label = describe({"op": "browser", "action": b_act}, self.obs)
            if self._is_remote_hands():
                err = "host browser CDP is unavailable for remote VM/container targets"
                self.steps.append(f"{label} (failed: {err})")
                self.notes.append(f"{label}: failed, {err}")
                return label, f"failed: {err}", True
            cdp = getattr(self, "browser_cdp", None)
            if cdp is None:
                return label, "browser plane unavailable", True
            is_mutating = b_act in ("goto", "click", "fill", "eval")
            is_irrev = _strict_bool(act.get("irreversible"), False)
            if is_mutating:
                risky_b = f"browser {b_act}" if is_irrev else ""
                if not await self._confirm_and_gate(
                    exec_gen=exec_gen,
                    exec_lease=exec_lease,
                    label=label,
                    risky_reason=risky_b,
                    expected_news=start_news,
                    expected_request=start_request,
                ):
                    return label, "Stopped", False

            async def _browser_before_dispatch() -> bool:
                return await self._confirm_and_gate(
                    exec_gen=exec_gen,
                    exec_lease=exec_lease,
                    label=label,
                    risky_reason="",
                    expected_news=start_news,
                    expected_request=start_request,
                )

            def _browser_is_aborted() -> bool:
                arb = getattr(self, "arbiter", None)
                gate_b = getattr(self, "_audio_gate", None)
                if getattr(self, "_gen", 0) != exec_gen or (getattr(self, "_audio_stopped", False) and not getattr(self, "continuous", False)):
                    return True
                if int(getattr(self, "news", 0)) != start_news or getattr(self, "_audio_redirect", False) or str(getattr(self, "request", "")) != start_request:
                    return True
                if gate_b is not None and not gate_b.is_set():
                    return True
                if arb is not None and exec_lease is not None and not arb.valid(exec_lease[0], exec_lease[1]):
                    return True
                return False

            self._last_act_browser_tab_id = ""
            self._last_act_browser_tab_url = ""
            self._last_act_browser_discovery_failed = False
            res = await cdp.run(
                b_act,
                act,
                before_dispatch=_browser_before_dispatch if is_mutating else None,
                is_aborted=_browser_is_aborted if is_mutating else None,
            )
            self._last_act_browser_tab_id = str(res.get("tab_id") or "")
            self._last_act_browser_tab_url = str(res.get("tab_url") or "")
            self._last_act_browser_discovery_failed = bool(res.get("discovery_failed"))
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return label, "Stopped", False
            if not res.get("ok"):
                err = str(res.get("error") or "browser action failed")
                if err == "aborted":
                    return label, "Stopped", False
                self.steps.append(f"{label} (failed: {err[:60]})")
                self.notes.append(f"{label}: {err}")
                return label, err, True
            if b_act == "snapshot":
                snap = res.get("snapshot") or {}
                items = snap.get("items") or []
                lines = [
                    f"URL: {snap.get('url')} | Title: {snap.get('title')} | Viewport: {snap.get('viewport')}",
                    *[
                        f"[{it['ref']}] {it['role']} {it.get('name', '')!r}"
                        + (f" val={it['value']!r}" if it.get("value") else "")
                        + f" @{it['x']},{it['y']}"
                        for it in items[:60]
                    ],
                ]
                if snap.get("text_preview"):
                    lines.append("Visible text: " + str(snap["text_preview"])[:600])
                note = "\n".join(lines)
            elif b_act == "tabs":
                tabs = res.get("tabs") or []
                note = f"Tabs ({len(tabs)}, {res.get('mode')}):\n" + "\n".join(
                    f"- {t.get('id')} {t.get('title')!r} -> {t.get('url')}" for t in tabs[:20]
                )
            elif b_act == "eval":
                note = f"JS result: {str(res.get('value'))[:2000]}"
            else:
                note = f"OK ({res.get('mode')}): {res.get('clicked') or res.get('url') or res.get('value') or 'done'}"
            self.steps.append(label)
            self.notes.append(f"{label}: {note}")
            return label, note, False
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
            if not cmd:
                return "shell", "missing cmd; not executed", True
            is_risky, why_risky = local_tools.classify_shell_safety(cmd)
            risky_reason = f"run shell ({why_risky or 'irreversible'})" if (is_risky or _strict_bool(act.get("irreversible"), False)) else ""
            if not await self._confirm_and_gate(
                exec_gen=exec_gen,
                exec_lease=exec_lease,
                label=f"Shell {cmd[:28]}",
                risky_reason=risky_reason,
                expected_news=start_news,
                expected_request=start_request,
            ):
                return f"shell {cmd[:40]}", "Stopped", True
            if hasattr(self.hands, "run_shell"):
                res = await self.hands.run_shell(cmd)
            elif self._is_remote_hands():
                err = "guest shell unavailable on this remote target"
                self.steps.append(f"Shell {cmd[:32]} (failed: {err})")
                self.notes.append(f"Shell {cmd[:40]}: failed, {err}")
                return f"shell {cmd[:40]}", f"failed: {err}", True
            else:
                res = await local_tools.run_safe_shell(
                    cmd,
                    timeout_s=float(act.get("timeout_s") or 15.0),
                    cwd=(str(act["cwd"]) if act.get("cwd") is not None else ""),
                )
            if getattr(self, "_gen", 0) != exec_gen or getattr(self, "_audio_stopped", False):
                return f"shell {cmd[:40]}", "Stopped", False
            step_lbl = f"Shell {cmd[:32]}" + ("" if res["ok"] else f" (failed: exit={res['exit_code']})")
            self.steps.append(step_lbl)
            note = f"exit={res['exit_code']}:\n{str(res['output'])[:2500]}"
            self.notes.append(f"Shell {cmd[:40]}: {note}")
            return f"shell {cmd[:40]}", note, not res["ok"]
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
                if best_eid_c is not None and py > 28.0 and best_role_c in ("TextField", "TextArea", "ComboBox", "SearchField", "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"):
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
            if "text" not in act or not isinstance(act.get("text"), str):
                return "Type", "failed: missing or non-string required 'text' field", True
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
                    type_irrev = _strict_bool(act.get("irreversible"), False)
                    if type_irrev:
                        if not await self._confirm_and_gate(
                            exec_gen=exec_gen,
                            exec_lease=exec_lease,
                            label=f"Type at ({self._told_at(act)})",
                            risky_reason="click target and enter text (irreversible)",
                            expected_news=start_news,
                            expected_request=start_request,
                        ):
                            return f"Click ({self._told_at(act)})", "Stopped", False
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
                    if type_irrev:
                        act = {**act, "irreversible": False}
                    at = None
            txt_val = act["text"]
            use_keys = _strict_bool(act.get("keystrokes"), False) and txt_val.isascii()
            op = {
                "op": "type",
                "text": txt_val,
                "enter": _strict_bool(act.get("enter"), False),
                "replace": _strict_bool(act.get("replace"), False),
                "keys": use_keys,
                **({"id": eid} if eid is not None else ({"x": at["x"], "y": at["y"]} if at else {})),
            }
        elif kind == "key":
            raw_combo = str(act.get("combo") or "")
            if has_disallowed_key_whitespace(raw_combo):
                return f"Key {raw_combo.strip()}", f"invalid key combo: {raw_combo!r}", True
            combo = raw_combo.strip(" \t")
            if not combo:
                return "Key", "missing combo; not executed", True
            if is_quit_combo(combo) or key_triggers_quit_with_held(combo, getattr(self, "_held_keys", ())):
                return f"Key {combo}", "refused: cmd+q is blocked; use cmd+w to close window/tab", True
            t_val, t_err = parse_positive_int(
                act.get("times"),
                present=("times" in act),
                default=1,
                min_val=1,
                max_val=100,
                field="times",
            )
            if t_err or t_val is None:
                return f"Key {combo}", t_err or "invalid times", True
            op = {"op": "key", "combo": combo, "times": t_val}
        elif kind == "scroll":
            if "dy" not in act:
                return "Scroll", "failed: missing required integer 'dy' field", True
            dy_s, dy_err_s = parse_strict_int(act["dy"], field="dy")
            if dy_err_s or dy_s is None:
                return "Scroll", f"failed: {dy_err_s or 'invalid scroll dy'}", True
            op = {"op": "scroll", "dy": dy_s, **tgt}
        elif kind == "drag":
            try:
                raw_path = act.get("path")
                if not isinstance(raw_path, list):
                    return "Drag", "needs at least 2 points", True
                pts = []
                for q in raw_path:
                    if not isinstance(q, (list, tuple)) or len(q) < 2:
                        raise ValueError(f"invalid drag point: {q!r}")
                    pts.append(self._point({"x": q[0], "y": q[1]}))
            except (ValueError, TypeError, OverflowError) as exc_dg:
                return "Drag", f"failed: {exc_dg}", True
            if len(pts) < 2:
                return "Drag", "needs at least 2 points", True
            self._last_act_screen_path = [
                [
                    0.0 if round(float(q["x"]), 2) == 0.0 else round(float(q["x"]), 2),
                    0.0 if round(float(q["y"]), 2) == 0.0 else round(float(q["y"]), 2),
                ]
                for q in pts
            ]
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
            try:
                now, to = (self._point({"x": q[0], "y": q[1]}) for q in (now, to))
            except (ValueError, TypeError, OverflowError) as exc_cy:
                return "Carry", f"failed: {exc_cy}", True
            op = {"op": "drag", "path": [self._carry([now["x"], now["y"]], [to["x"], to["y"]])], "step_us": 3000, "hold": True}
        elif kind == "release":
            op = {"op": "release"}
        elif kind == "select":
            if "to_id" in act:
                to_eid, to_err = parse_element_id(act.get("to_id"), field="to_id", allow_str=False)
                if to_err or to_eid is None:
                    return "Select", to_err or "invalid to_id", True
                op = {"op": "select", "id": eid, "to_id": to_eid}
            else:
                op = {"op": "select", "id": eid}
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
        elif kind in ("copy_screen", "capture_screen"):
            op = {"op": "capture_screen"}
        elif kind == "close_window":
            op = {"op": "close_window"}
        else:
            return str(kind), "unknown action type", True
        self._perform_origin = (exec_gen, exec_lease)
        try:
            ok, note, dead = await self._perform(op, _strict_bool(act.get("irreversible"), False))
        finally:
            self._perform_origin = None
        return describe(op, self.obs), note, dead or not ok
