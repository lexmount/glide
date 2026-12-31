"""Fast-hands visual reflex loop and steady-pace repeater.

Uses capability-based default-deny control allowlisting (`self.may` / `self.off_limits`):
every interactive accessibility control in the window is protected automatically unless
explicitly authorized by the planner in `press`, eliminating regex control denylists.
"""

from __future__ import annotations

import asyncio
import collections
import json
import math
import time

import httpx

from . import config
from .text_utils import extract_numbers

PROMPT = """You are the fast hands of an agent that operates this computer. Look at the picture and act at once. Never explain.
What to do: {do}
{moving}Answer with one line per action, at most {most}, most urgent first:
click X Y
move X Y
drag X Y X Y
key NAME (a letter, a digit, space, enter, left, right, up, down)
hold NAME (keep this key down until your next answer; an answer without hold lets go; two keys at once: hold NAME+NAME)
X and Y go from 0 to 1000 across and down the picture. Only act on what is in this picture. If nothing is to be done right now, answer: none
If the picture is about something else than what to do above, answer: stuck"""
MOVING = "Things move: your action lands about {late:.1f} seconds after the last picture, so aim at where the target will be then.{two}\n"
WAYS = ("click", "move", "drag", "key", "hold")
_ACTIONS = frozenset({"click", "move", "drag", "key", "hold", "none", "stuck"})
_CONTROL_ROLES = frozenset({
    "button", "link", "menuitem", "tab", "checkbox", "radio", "radiobutton",
    "slider", "combobox", "disclosuretriangle", "triangle", "icon",
    "textfield", "textarea", "searchfield", "popupbutton", "menubutton",
})


def _is_control_role(role: str) -> bool:
    low = str(role or "").strip().lower()
    if low.startswith("ax"):
        low = low[2:]
    return low in _CONTROL_ROLES


def _parse_reflex_line(line: str) -> tuple[str, str] | None:
    """Parse one `ACTION args...` line without regexes."""
    s = (line or "").strip().lstrip("-*•>0123456789.) \t")
    if not s:
        return None
    i = 0
    while i < len(s) and s[i].isalpha():
        i += 1
    cmd = s[:i].lower()
    if cmd not in _ACTIONS:
        return None
    rest = s[i:].lstrip(" \t:(")
    return cmd, rest


def _parse_hold_keys(rest: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in rest.lower():
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            tok = "".join(buf)
            if tok not in out:
                out.append(tok)
            buf.clear()
    if buf:
        tok = "".join(buf)
        if tok not in out:
            out.append(tok)
    return out[:3]


def _parse_single_key(rest: str) -> str:
    tok = rest.strip().split()[0] if rest.strip() else ""
    return tok.strip("()\"',").lower()


class Reflex:
    def __init__(self, front, spec: dict, log):
        self.front, self.hands, self.spec, self.log = front, front.hands, spec, log
        self.http = httpx.AsyncClient(
            timeout=6,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=60.0),
        )
        self.key = config.secret(spec["key"])
        self.do, self.moving = "", False
        self.act: dict = {}
        self.use: list[str] = list(WAYS)
        self.obs: dict = front.obs or {}
        self.may: set[tuple] = set()
        self.off_limits: dict[tuple, list[float]] = {}
        self.met: dict[tuple, list[float]] = {}
        self.kept_off: collections.Counter = collections.Counter()
        self.applied = 0
        self.did: collections.deque = collections.deque(maxlen=60)
        self.held: list[str] = []
        self.ms: collections.deque = collections.deque(maxlen=20)
        self.looks = self.acts = self.gone = self.stuck = 0
        self.lock = asyncio.Lock()
        self.last_seen: tuple[float, dict] | None = None
        self.fails = 0
        self._origin_gen: int = getattr(front, "_gen", 0)
        self._origin_lease = getattr(front, "_active_lease", None)
        arb = getattr(front, "arbiter", None)
        self._origin_epoch: int | None = self._origin_lease[1] if self._origin_lease is not None else (arb.epoch if arb is not None else None)

    def rules(self, act: dict) -> None:
        self.do, self.moving = str(act.get("do") or self.do)[:900], bool(act.get("moving"))
        use = act.get("use") if isinstance(act.get("use"), list) else None
        if use is not None:
            keys = {"key", "hold"} if {"key", "hold"} & set(map(str, use)) else set()
            self.use = [k for k in WAYS if k in use or k in keys]
            if not self.use:
                raise ValueError("no supported actions in use")
        if isinstance(act.get("press"), list):
            named = {tuple(x) for x in act["press"] if isinstance(x, (list, tuple)) and len(x) == 2}
            self.may = named | {(e.get("role"), e.get("name")) for e in self.obs.get("elements") or [] if e.get("id") in act["press"]}
        self.act = {**act, "do": self.do, "use": self.use, "press": [list(x) for x in self.may]}
        self.off_limits = {k: v for k, v in {**self._controls(self.obs), **self.off_limits}.items() if k[:2] not in self.may}
        self.stuck = 0

    @staticmethod
    def _controls(obs: dict) -> dict[tuple, list[float]]:
        """Map every visible interactive control `(role, name, index)` -> `[x, y, w, h]`."""
        out: dict[tuple, list[float]] = {}
        for e in obs.get("elements") or []:
            if e.get("name") and not e.get("off") and _is_control_role(str(e.get("role") or "")):
                n = sum(1 for k in out if k[:2] == (e.get("role"), e["name"]))
                out[(e.get("role"), e["name"], n)] = [
                    float(e["x"]), float(e["y"]), float(e.get("w") or 60), float(e.get("h") or 28)
                ]
        return out

    async def run(self) -> None:
        every, flying = float(self.spec.get("every_s", 0.3)), set()
        prev, prev_shot, asked, n = None, None, 0.0, 0
        try:
            while self.stuck < 3 and self.fails < 6:
                t0 = time.perf_counter()
                rect = self.front._win_rect()
                body = {"max_width": int(self.spec.get("shot_px", 960)), "quality": 0.6, **({"rect": rect} if rect else {})}
                shot, grid = await asyncio.gather(self.hands.call("/screenshot", body), self.front._grid(240, rect))
                if shot.get("image") and len(flying) < int(self.spec.get("at_once", 3)):
                    if self.front._moved(prev, grid) != 0 or t0 - asked > 1.2:
                        n, asked = n + 1, t0
                        task = asyncio.create_task(self._look(n, t0, shot, prev_shot if self.moving else None, grid, rect))
                        flying.add(task)
                        task.add_done_callback(flying.discard)
                    prev, prev_shot = grid, shot
                await asyncio.sleep(max(0.02, every - (time.perf_counter() - t0)))
        finally:
            for t in list(flying):
                t.cancel()
            await asyncio.shield(self._let_go())

    async def _let_go(self) -> None:
        if self.held:
            keys = self.held
            self.held = []
            if not self._preempted(self._origin_gen, self._origin_lease, self._origin_epoch):
                await self.hands.act({"op": "hold", "keys": []})
            else:
                self.log(f"reflex: skipped release of {keys} after preemption")

    async def _look(self, n: int, t0: float, shot: dict, before: dict | None, grid: bytes | None, rect) -> None:
        late = sum(self.ms) / len(self.ms) / 1000 if self.ms else 0.9
        text = PROMPT.format(
            do=self.do,
            most=4,
            moving=MOVING.format(
                late=late,
                two=" The first picture was taken 0.3 seconds before the last one." if before else "",
            )
            if self.moving
            else "",
        )
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s["image"]}} for s in (before, shot) if s
        ]
        body = {
            "model": self.spec["model"],
            "stream": True,
            "max_tokens": 90,
            "temperature": 0,
            "messages": [{"role": "user", "content": content}],
            **self.spec.get("extra", {}),
        }
        self.looks += 1
        buf, holds, out = "", None, []
        try:
            async with self.http.stream(
                "POST",
                self.spec["base_url"].rstrip("/") + "/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.key}"},
            ) as r:
                if r.status_code != 200:
                    self.fails += 1
                    self.log(f"reflex: HTTP {r.status_code}: {(await r.aread())[:160]!r}")
                    return
                async for line in r.aiter_lines():
                    if self._preempted(self._origin_gen, self._origin_lease, self._origin_epoch):
                        return
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    choice = (json.loads(line[6:]).get("choices") or [{}])[0]
                    buf += (choice.get("delta") or {}).get("content") or ""
                    while "\n" in buf:
                        one, buf = buf.split("\n", 1)
                        out.append(one)
                        holds = await self._do(one, n, t0, shot, grid, rect) or holds
            if self._preempted(self._origin_gen, self._origin_lease, self._origin_epoch):
                return
            out.append(buf)
            holds = await self._do(buf, n, t0, shot, grid, rect) or holds
            self.fails = 0
        except (httpx.HTTPError, ValueError) as exc:
            self.fails += 1
            self.log(f"reflex: {type(exc).__name__}: {exc}")
            return
        if n >= self.applied:
            self.applied = n
            if self.held and holds is None:
                await self._let_go()
            text_out = " / ".join(x.strip() for x in out if x.strip())
            self.stuck = self.stuck + 1 if text_out.lower().startswith("stuck") else 0
            if self.stuck <= 1:
                self.last_seen = (t0, shot)

    def _preempted(self, gen0: int, lease0, epoch0: int | None) -> bool:
        if getattr(self.front, "_gen", 0) != gen0:
            return True
        if getattr(self.front, "_audio_stopped", False) and not getattr(self.front, "continuous", False):
            return True
        arbiter = getattr(self.front, "arbiter", None)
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

    async def _do(self, line: str, n: int, t0: float, shot: dict, grid: bytes | None, rect) -> list[str] | None:
        parsed = _parse_reflex_line(line)
        if not parsed or n < self.applied or parsed[0] in ("none", "stuck"):
            return None
        kind, rest = parsed
        if kind not in self.use:
            self.kept_off[kind] += 1
            return None
        gen0 = self._origin_gen
        lease0 = self._origin_lease
        epoch0 = self._origin_epoch
        async with self.lock:
            gate = getattr(self.front, "_audio_gate", None)
            while gate is not None and not gate.is_set():
                await gate.wait()
            if self._preempted(gen0, lease0, epoch0):
                return None
            if n < self.applied:
                return None
            self.applied = n
            if kind == "hold":
                keys = _parse_hold_keys(rest)
                if {"left", "right"} <= set(keys) or {"up", "down"} <= set(keys):
                    return None
                fresh, self.held = keys != self.held, keys
                await self.hands.act({"op": "hold", "keys": keys, **self._where()})
                if fresh:
                    self._note("hold", " ".join(keys), t0, f"Hold {'+'.join(keys)}")
                return keys
            if kind == "key":
                k = _parse_single_key(rest)
                if not k or self._repeats("key", k, t0):
                    return None
                r = await self.hands.act({"op": "key", "combo": k, **self._where()})
                self._note("key", k, t0, f"Key {k}" + ("" if r.get("ok") else f" (failed: {r.get('error')})"))
                return None
            v = extract_numbers(rest)
            w, h, k = shot["width"], shot["height"], shot["pt_per_px"]
            pts = [
                [shot["origin_x"] + v[i] / 1000 * w * k, shot["origin_y"] + v[i + 1] / 1000 * h * k]
                for i in range(0, len(v) - 1, 2)
                if 0 <= v[i] <= 1000 and 0 <= v[i + 1] <= 1000
            ]
            if not pts or (kind == "drag" and len(pts) < 2):
                return None
            at = pts[0]
            if kind == "click":
                if self._repeats("click", at, t0):
                    return None
                if not self.moving and not await self._still_there(at, grid, rect):
                    self.gone += 1
                    return None
                if self._keep_off(at):
                    return None
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if self._preempted(gen0, lease0, epoch0):
                    return None
                await self.hands.act({"op": "click", "x": at[0], "y": at[1], "quick": True})
            elif kind == "move":
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if getattr(self.front, "_audio_stopped", False) and not getattr(self.front, "continuous", False):
                    return None
                await self.hands.act({"op": "hover", "x": at[0], "y": at[1], "quick": True})
            else:
                if self._keep_off(at):
                    return None
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if getattr(self.front, "_audio_stopped", False) and not getattr(self.front, "continuous", False):
                    return None
                await self.hands.act({"op": "drag", "path": pts, "step_us": 1500})
            self._note(kind, at, t0, {"click": "Click", "move": "Move", "drag": "Drag"}[kind] + f" ({v[0]:.0f}, {v[1]:.0f})")
        return None

    def _where(self) -> dict:
        return {"expect_pid": self.front.work_pid} if self.front.work_pid else {}

    def _note(self, kind: str, what, t0: float, label: str) -> None:
        now = time.perf_counter()
        self.did.append((now, kind, what, label))
        self.acts += 1
        self.ms.append((now - t0) * 1000)
        self.front.t_last_act = now
        self.log(f"reflex: {label}, {(now - t0) * 1000:.0f} ms after the picture")

    def _repeats(self, kind: str, what, t0: float) -> bool:
        for when, k, w, _ in reversed(self.did):
            if when + 0.12 < t0:
                return False
            if k == kind and (w == what if kind == "key" else math.dist(w, what) < 45):
                return True
        return False

    async def _still_there(self, at: list[float], grid: bytes | None, rect) -> bool:
        now = await self.front._grid(240, rect)
        if not grid or not now or len(grid) != len(now) or not rect:
            return True
        size = rect[2] / 240
        cx, cy, rows = int((at[0] - rect[0]) / size), int((at[1] - rect[1]) / size), len(now) // 240
        cells = [
            r * 240 + c
            for r in range(max(0, cy - 3), min(rows, cy + 4))
            for c in range(max(0, cx - 3), min(240, cx + 4))
        ]
        return sum(1 for i in cells if abs(grid[i] - now[i]) > 40) < len(cells) * 0.4

    def _keep_off(self, at: list[float]) -> bool:
        """Default-deny guard: block any interactive UI control not explicitly authorized in `self.may`."""
        for (_, name, _), (x, y, w, h) in self.off_limits.items():
            if abs(at[0] - x) <= w / 2 + 3 and abs(at[1] - y) <= h / 2 + 3:
                self.kept_off[name] += 1
                self.log(f"reflex: unauthorized control {name!r}, blocked")
                return True
        return False

    def same(self, act: dict) -> bool:
        press = {(e.get("role"), e.get("name")) for e in self.obs.get("elements") or [] if e.get("id") in (act.get("press") or [])}
        return (
            str(act.get("do") or "") in ("", self.do)
            and bool(act.get("moving")) == self.moving
            and act.get("use", self.use) == self.use
            and ("press" not in act or press == self.may)
        )

    def relocate(self, obs: dict) -> None:
        if not obs.get("elements"):
            return
        self.obs, there = obs, self._controls(obs)
        for k, v in there.items():
            if k[:2] not in self.may and (k in self.off_limits or self.met.get(k) == v):
                self.off_limits[k] = v
        self.off_limits = {k: v for k, v in self.off_limits.items() if k in there or k in self.met}
        self.met = there

    def report(self) -> str:
        now = time.perf_counter()
        last = [f"{now - when:.1f}s ago {label}" for when, _, _, label in list(self.did)[-8:]]
        late = sum(self.ms) / len(self.ms) if self.ms else 0
        return (
            f"Observed {self.looks} times, acted {self.acts} times (avg latency {late / 1000:.1f}s), "
            f"skipped {self.gone} stale targets. "
            + (f"Blocked: {', '.join(f'{k} x{n}' for k, n in self.kept_off.most_common(4))}. " if self.kept_off else "")
            + "Recent: "
            + ("; ".join(last) or "none yet")
        )


class Repeat:
    """Steady-pace repetition of a single safe click or key without per-step model roundtrips."""

    def __init__(self, front, spec: dict, log):
        self.front, self.hands, self.log = front, front.hands, log
        self.act: dict = {}
        self.what, self.every, self.times = "", 0.8, 0
        self.at: list[float] | None = None
        self.who: tuple | None = None
        self.looks = self.acts = self.gone = self.stuck = 0
        self.last_seen = None
        self.why_not = ""

    def rules(self, act: dict) -> None:
        do = act.get("do") if isinstance(act.get("do"), dict) else {}
        kind, who = do.get("type"), act.get("who")
        if kind == "click" and do.get("id") is not None:
            e = next(
                (
                    e
                    for e in self.front.obs.get("elements") or []
                    if (e.get("id") == do["id"] if not who else [e.get("role"), e.get("name")] == who)
                ),
                None,
            )
            if not e:
                raise ValueError("unknown element id")
            self.at, self.who = [float(e["x"]), float(e["y"])], (e.get("role"), e.get("name"))
            self.what = f"Click {str(e.get('name') or '')[:24] or do['id']}"
        elif kind == "click" and do.get("x") is not None and do.get("y") is not None:
            p = self.front._point({"x": do["x"], "y": do["y"]})
            self.at, self.who, self.what = [p["x"], p["y"]], None, f"Click point ({do['x']}, {do['y']})"
        elif kind == "key" and do.get("combo"):
            self.at, self.who, self.what = None, None, f"Key {do['combo']}"
        else:
            raise ValueError("repeat only supports click or key")
        if do.get("irreversible") is not False or act.get("irreversible") is True:
            raise ValueError("irreversible or unverified actions cannot be repeated")
        self.act = {**act, **({"who": list(self.who)} if self.who else {})}
        self.every_ms = int(act.get("every_ms") or 800)
        self.every = min(10.0, max(0.12, float(self.every_ms) / 1000))
        self.times = max(0, int(act.get("times") or 0))

    def same(self, act: dict) -> bool:
        return (
            act.get("do") == self.act.get("do")
            and int(act.get("every_ms") or 800) == self.every_ms
            and max(0, int(act.get("times") or 0)) == self.times
        )

    def relocate(self, obs: dict) -> None:
        if self.who:
            e = next((e for e in obs.get("elements") or [] if (e.get("role"), e.get("name")) == self.who and not e.get("off")), None)
            if e:
                self.at = [float(e["x"]), float(e["y"])]
                if isinstance(self.act.get("do"), dict):
                    self.act = {**self.act, "do": {**self.act["do"], "id": e["id"]}}

    async def run(self) -> None:
        pid = {"expect_pid": self.front.work_pid} if self.front.work_pid else {}
        looks_like, off, due = None, 0, time.perf_counter()
        gate = getattr(self.front, "_audio_gate", None)
        arbiter = getattr(self.front, "arbiter", None)
        gen0 = getattr(self, "_origin_gen", getattr(self.front, "_gen", 0))
        lease0 = getattr(self, "_origin_lease", getattr(self.front, "_active_lease", None))
        epoch0 = getattr(self, "_origin_epoch", lease0[1] if lease0 is not None else (arbiter.epoch if arbiter is not None else None))

        def _preempted() -> bool:
            if getattr(self.front, "_gen", 0) != gen0:
                return True
            if getattr(self.front, "_audio_stopped", False) and not getattr(self.front, "continuous", False):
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

        while not self.times or self.acts < self.times:
            while gate is not None and not gate.is_set():
                await gate.wait()
            if _preempted():
                return
            if self.at:
                now = await self.front._patch({"x": self.at[0], "y": self.at[1]})
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if _preempted():
                    return
                if looks_like and now and self.front._moved(looks_like, now, 40) > len(now) * 0.6:
                    off += 1
                    if off >= 2:
                        self.stuck = 3
                        return
                else:
                    off = 0
                    while gate is not None and not gate.is_set():
                        await gate.wait()
                    if _preempted():
                        return
                    r = await self.hands.act({"op": "click", "x": self.at[0], "y": self.at[1], "quick": self.acts > 0})
                    if self.acts == 1:
                        looks_like = now
            else:
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if _preempted():
                    return
                r = await self.hands.act({"op": "key", "combo": self.act["do"]["combo"], **pid})
            if not off:
                if not r.get("ok"):
                    self.why_not = str(r.get("error"))
                    self.stuck = 3
                    return
                self.acts += 1
                self.front.t_last_act = time.perf_counter()
                if self.acts <= 3 or self.acts % 10 == 0:
                    self.log(f"repeat: {self.what}, {self.acts}")
            due = max(due + self.every, time.perf_counter() + 0.05)
            await asyncio.sleep(due - time.perf_counter())

    def report(self) -> str:
        return (
            f"Every {self.every * 1000:.0f} ms, executed {self.acts} times"
            + (f" of {self.times}" if self.times else "")
            + (f", stopped: {self.why_not}" if self.why_not else "")
        )

    @property
    def do(self) -> str:
        return "Repeat " + self.what
