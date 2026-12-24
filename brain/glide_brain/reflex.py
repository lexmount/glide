"""The fast hands: for work where the screen will not wait.

The strong model takes seconds a look; a thing that is there for a second is
gone by then. It takes no thought to hit it though, only eyes. So the strong
model writes down in a sentence or two what to do when what is seen, and a
small vision model that does not think does it, several looks a second, each
answered in well under one. Meanwhile the strong model looks in every few
seconds, corrects the rules or takes over again (`RealtimeFront._reflex`).

Looks overlap, so what matters is how old an answer is, not how many fit in a
second. An answer is about the picture it was given; before acting on it:
- answers that arrive after a newer one has been acted on are dropped;
- the same thing is not done twice on pictures taken before the first time;
- what it points at is followed on the Mac itself, some twenty times a second,
  from the picture to this moment (`Eyes`): the click goes where the thing is
  now, or nowhere when it is gone. No model has to say whether things move.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import math
import re
import time

import httpx

from . import config

PROMPT = """You are the fast hands of an agent that operates this computer. Look at the picture and act at once. Never explain.
What to do: {do}
{point}Answer with one line per action, at most {most}, most urgent first. A line is only one of these, with nothing after it:
{ways}
If nothing is to be done right now, answer: none
If the picture is about something else than what to do above, answer: stuck"""
POINT = ("Point at things where they are in the picture; if they move, that is taken care of. "
         "X and Y go from 0 to 1000 across and down the picture.\n")
WAYS = {
    "click": "click X Y",
    "move": "move X Y",
    "drag": "drag X Y X Y",
    "key": "key NAME",
    "hold": "hold NAME",
}
KEYS = "NAME is a letter, a digit, space, enter, left, right, up or down.\n"
HOLD = "hold keeps the key down until your next answer; an answer without hold lets go. Two keys at once: hold NAME+NAME\n"
WHEN = ("when X1 Y1 reaches X2 Y2 {then}\n(for something on its way: X1 Y1 is where it is now, X2 Y2 is where it has to be; the "
        "action is done at the moment it gets there. Use it whenever the right moment matters, always with both places, "
        "one line per thing on its way.)\n")
# What a person would press on purpose. The fast hands leave these alone unless they were named to them.
CONTROL = re.compile(r"Button|Link|MenuItem|Tab|CheckBox|Slider|ComboBox|Triangle|Icon|TextField|TextArea|SearchField|按钮|链接|输入框|下拉框")


def prompt(do: str, use: list[str], most: int = 4) -> str:
    """Only the ways it may act are in it: what is not offered is hardly ever tried."""
    then = [w for k, w in (("key", "key NAME"), ("click", "click")) if k in use]
    ways = "\n".join(WAYS[k] for k in WAYS if k in use) + "\n" + "".join(WHEN.format(then=w) for w in then[:1])
    if len(then) > 1:
        ways += "when X1 Y1 reaches X2 Y2 click\n"
    ways += (KEYS if {"key", "hold"} & set(use) else "") + (HOLD if "hold" in use else "")
    return PROMPT.format(do=do, most=most, ways=ways.strip(), point=POINT if set(use) - {"hold"} else "")


LINE = re.compile(r"^\W*(click|move|drag|key|hold|when|none|stuck)\b[\s:(]*(.*)$", re.I)


class Eyes:
    """Watches the window as a small grey picture and follows what was pointed at."""

    COLS = 360  # cells across

    def __init__(self, front):
        self.front, self.rect = front, None
        self.seen: collections.deque = collections.deque(maxlen=90)  # (when, picture)

    async def run(self) -> None:
        while True:
            t0 = time.perf_counter()
            rect = self.front._win_rect()
            if rect != self.rect:
                self.rect = rect
                self.seen.clear()
            g = await self.front._grid(self.COLS, rect)
            if g and (not self.seen or len(g) == len(self.seen[-1][1])):
                self.seen.append(((t0 + time.perf_counter()) / 2, g))
            await asyncio.sleep(max(0.01, 0.05 - (time.perf_counter() - t0)))

    def follow(self, at: list[float], since: float, lead: float = 0.04) -> list[float] | None:
        """Where the thing that was at `at` in the picture of `since` will be
        in `lead` seconds. None when it is gone."""
        got = self.track(at, since)
        if not got:
            return None
        (x, y), (vx, vy), t = got
        ahead = time.perf_counter() - t + lead if vx or vy else 0
        return [x + vx * ahead, y + vy * ahead]

    def arrives(self, at: list[float], since: float, to: list[float]) -> float | None:
        """When (perf_counter) the thing now at `at` is nearest to `to`, if it
        is heading there. None when it is gone, still, or going elsewhere."""
        got = self.track(at, since)
        if not got:
            return None
        (x, y), (vx, vy), t = got
        speed = math.hypot(vx, vy)
        if speed < 20:
            return None
        dx, dy = to[0] - x, to[1] - y
        along = (dx * vx + dy * vy) / speed
        aside = abs(dx * vy - dy * vx) / speed
        return t + along / speed if aside < max(40, 0.35 * abs(along)) else None

    def track(self, at: list[float], since: float) -> tuple[tuple, tuple, float] | None:
        """(where it is, how fast it goes, when that was); None when it is gone."""
        frames = [f for f in self.seen if f[0] >= since - 0.08]
        here = ((at[0], at[1]), (0.0, 0.0), time.perf_counter())
        if len(frames) < 2 or not self.rect:
            return here
        n = min(range(len(frames)), key=lambda k: abs(frames[k][0] - since))
        cell, cols, rows = self.rect[2] / self.COLS, self.COLS, len(frames[0][1]) // self.COLS
        x0, y0 = (at[0] - self.rect[0]) / cell, (at[1] - self.rect[1]) / cell
        x, y, spots, was = int(x0), int(y0), [], None

        def look(g: bytes, x: int, y: int) -> list[int] | None:
            if not (size <= x < cols - size and size <= y < rows - size):
                return None
            return [g[(y + dy) * cols + x + dx] for dx, dy in spots]
        for size in (5, 9, 13):
            # Big enough to show an edge both ways: the middle of a plain thing
            # looks the same a little to the side.
            step = 1 if size == 5 else 2
            spots = [(dx, dy) for dy in range(-size, size + 1, step) for dx in range(-size, size + 1, step)
                     if dx * dx + dy * dy <= size * size + 1 and (step == 2 or (dx + dy) % 2 == 0)]
            now = look(frames[n][1], x, y)
            if now is None:
                break
            was, kept = now, (size, spots)
            slips = [look(frames[n][1], x + dx, y + dy) for dx, dy in ((2, 0), (0, 2), (-2, 0), (0, -2))]
            if all(o and sum(abs(a - b) for a, b in zip(was, o)) > 5 * len(was) for o in slips):
                break
        if was is None or max(was) - min(was) < 14:
            return here  # at the edge, or nothing to tell it by
        size, spots = kept  # (a bigger one may not have fitted)
        def unlike(g: bytes, x: int, y: int, best: float) -> float:
            now = look(g, x, y)
            if now is None:
                return 255.0
            limit, total = best * len(was), 0
            for a, b in zip(was, now):
                total += abs(a - b)
                if total > limit:
                    return 255.0
            return total / len(was)
        path, lost, v = [(frames[n][0], x, y)], 0, (0.0, 0.0)
        for t, g in frames[n + 1:]:
            t1, x1, y1 = path[-1]
            gx, gy = round(x1 + v[0] * (t - t1)), round(y1 + v[1] * (t - t1))
            best, where = unlike(g, gx, gy, 255.0), (gx, gy)
            if best > 9:  # not simply where it was heading: look around
                reach = 5 if len(path) > 2 else 12
                for dy in range(-reach, reach + 1):
                    for dx in range(-reach, reach + 1):
                        d = unlike(g, gx + dx, gy + dy, best)
                        if d < best - 0.5:
                            best, where = d, (gx + dx, gy + dy)
            if best > 26:
                lost += 1
                if lost >= 2:
                    return None
                continue
            lost = 0
            path.append((t, *where))
            back = next((q for q in reversed(path[:-1]) if t - q[0] >= 0.12), path[0])
            v = ((where[0] - back[1]) / (t - back[0]), (where[1] - back[2]) / (t - back[0])) if t > back[0] else v
        if lost:
            return None
        t, x, y = path[-1]
        if (x, y) == (path[0][1], path[0][2]) and max(abs(v[0]), abs(v[1])) < 8:
            return here
        if len(path) > 4:  # the speed over the last third of a second, cells being coarse
            back = next((q for q in reversed(path[:-1]) if t - q[0] >= 0.35), path[0])
            v = ((x - back[1]) / (t - back[0]), (y - back[2]) / (t - back[0]))
        return ((self.rect[0] + (x + x0 % 1) * cell, self.rect[1] + (y + y0 % 1) * cell), (v[0] * cell, v[1] * cell), t)


class Reflex:
    def __init__(self, front, spec: dict, log):
        self.front, self.hands, self.spec, self.log = front, front.hands, spec, log
        self.http = httpx.AsyncClient(timeout=6, trust_env=False)
        self.key = config.secret(spec["key"])
        self.do = ""
        self.act: dict = {}
        self.use: list[str] = list(WAYS)  # the ways it may act
        self.obs: dict = front.obs or {}
        self.may: set[tuple] = set()  # (role, name) of the controls it may press
        self.off_limits: dict[tuple, list[float]] = {}  # the others that are there, and where: x, y, w, h
        self.met: dict[tuple, list[float]] = {}  # controls seen since, not yet known to be there to stay
        self.kept_off: collections.Counter = collections.Counter()  # what it wanted to press and was not let
        self.eyes = Eyes(front)
        self.applied = 0  # the newest look acted on
        self.did: collections.deque = collections.deque(maxlen=60)  # (when, kind, where or which, label)
        self.held: list[str] = []
        self.ms: collections.deque = collections.deque(maxlen=20)  # picture to action
        self.looks = self.acts = self.gone = self.stuck = 0
        self.lock = asyncio.Lock()  # one pair of hands
        self.armed: list[tuple] = []  # (when, what, task): waiting for something to arrive
        self.last_seen: tuple[float, dict] | None = None  # the last picture that was still about the task
        self.fails = 0

    def rules(self, act: dict) -> None:
        self.do = str(act.get("do") or self.do)[:900]
        use = act.get("use") if isinstance(act.get("use"), list) else None
        if use is not None:
            keys = {"key", "hold"} if {"key", "hold"} & set(map(str, use)) else set()  # one is as harmless as the other
            self.use = [k for k in WAYS if k in use or k in keys]
            if not self.use:
                raise ValueError("use 里没有可用的动作")
        if isinstance(act.get("press"), list):
            named = {tuple(x) for x in act["press"] if isinstance(x, (list, tuple)) and len(x) == 2}  # (taken up again later)
            self.may = named | {(e.get("role"), e.get("name")) for e in self.obs.get("elements") or [] if e.get("id") in act["press"]}
        self.act = {**act, "do": self.do, "use": self.use, "press": [list(x) for x in self.may]}
        self.off_limits = {k: v for k, v in {**self._controls(self.obs), **self.off_limits}.items() if k[:2] not in self.may}
        self.stuck = 0

    @staticmethod
    def _controls(obs: dict) -> dict[tuple, list[float]]:
        """(role, name, which of those with that name): x, y, w, h."""
        out: dict[tuple, list[float]] = {}
        for e in obs.get("elements") or []:
            if e.get("name") and not e.get("off") and CONTROL.search(str(e.get("role"))):
                n = sum(1 for k in out if k[:2] == (e.get("role"), e["name"]))
                out[(e.get("role"), e["name"], n)] = [float(e["x"]), float(e["y"]), float(e.get("w") or 60), float(e.get("h") or 28)]
        return out

    async def run(self) -> None:
        """Look and act until cancelled, or until the picture is something else."""
        every, flying = float(self.spec.get("every_s", 0.3)), set()
        prev, asked, n = None, 0.0, 0
        eyes = asyncio.create_task(self.eyes.run())
        try:
            while self.stuck < 3 and self.fails < 6:
                t0 = time.perf_counter()
                rect = self.front._win_rect()
                body = {"max_width": int(self.spec.get("shot_px", 960)), "quality": 0.6, **({"rect": rect} if rect else {})}
                shot = await self.hands.call("/screenshot", body)
                taken = (t0 + time.perf_counter()) / 2
                grid = self.eyes.seen[-1][1] if self.eyes.seen else None
                if shot.get("image") and len(flying) < int(self.spec.get("at_once", 3)):
                    # A still screen was already answered; look at it once more now and then.
                    if self.front._moved(prev, grid) != 0 or t0 - asked > 1.2:
                        n, asked, prev = n + 1, t0, grid
                        task = asyncio.create_task(self._look(n, taken, shot))
                        flying.add(task)
                        task.add_done_callback(flying.discard)
                await asyncio.sleep(max(0.02, every - (time.perf_counter() - t0)))
        finally:
            for t in (eyes, *flying, *(x[2] for x in self.armed)):
                t.cancel()
            await asyncio.shield(self._let_go())

    async def _let_go(self) -> None:
        if self.held:
            self.held = []
            await self.hands.act({"op": "hold", "keys": []})

    async def _look(self, n: int, t0: float, shot: dict) -> None:
        content = [{"type": "text", "text": prompt(self.do, self.use)},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}}]
        body = {"model": self.spec["model"], "stream": True, "max_tokens": 90, "temperature": 0,
                "messages": [{"role": "user", "content": content}], **self.spec.get("extra", {})}
        self.looks += 1
        buf, holds, out = "", None, []
        try:
            async with self.http.stream("POST", self.spec["base_url"].rstrip("/") + "/chat/completions", json=body,
                                        headers={"Authorization": f"Bearer {self.key}"}) as r:
                if r.status_code != 200:
                    self.fails += 1
                    self.log(f"reflex: HTTP {r.status_code}: {(await r.aread())[:160]!r}")
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    choice = (json.loads(line[6:]).get("choices") or [{}])[0]
                    buf += (choice.get("delta") or {}).get("content") or ""
                    while "\n" in buf:  # each action as soon as it is spelled out
                        one, buf = buf.split("\n", 1)
                        out.append(one)
                        holds = await self._do(one, n, t0, shot) or holds
            out.append(buf)
            holds = await self._do(buf, n, t0, shot) or holds
            self.fails = 0
        except (httpx.HTTPError, ValueError) as exc:
            self.fails += 1
            self.log(f"reflex: {type(exc).__name__}: {exc}")
            return
        if n >= self.applied:
            self.applied = n
            if self.held and holds is None:
                await self._let_go()
            text = " / ".join(x.strip() for x in out if x.strip())
            self.stuck = self.stuck + 1 if text.lower().startswith("stuck") else 0
            if self.stuck <= 1:
                self.last_seen = (t0, shot)

    async def _do(self, line: str, n: int, t0: float, shot: dict) -> list[str] | None:
        """Carry out one line of an answer. Returns the keys to keep down, if it was about that."""
        m = LINE.match(line.strip())
        if not m or n < self.applied or m[1].lower() in ("none", "stuck"):
            return None
        kind, rest = m[1].lower(), m[2]
        if kind != "when" and kind not in self.use:
            self.kept_off[kind] += 1
            return None
        async with self.lock:
            if n < self.applied:  # a newer look got there first
                return None
            self.applied = n
            if kind == "when":
                self._arm(rest, t0, shot)
                return None
            if kind == "hold":
                keys = list(dict.fromkeys(re.findall(r"[a-z0-9]+", rest.lower())))[:3]
                if {"left", "right"} <= set(keys) or {"up", "down"} <= set(keys):
                    return None  # it cannot make up its mind
                fresh, self.held = keys != self.held, keys
                await self.hands.act({"op": "hold", "keys": keys, **self._where()})  # said again each time: the app lets go by itself
                if fresh:
                    self._note("hold", " ".join(keys), t0, f"按住 {'+'.join(keys)}")
                return keys
            if kind == "key":
                k = (re.findall(r"[^\s()\"',]+", rest) or [""])[0].lower()
                if not k or self._repeats("key", k, t0):
                    return None
                r = await self.hands.act({"op": "key", "combo": k, **self._where()})
                self._note("key", k, t0, f"按 {k}" + ("" if r.get("ok") else f"（失败：{r.get('error')}）"))
                return None
            v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", rest)]
            w, h, k = shot["width"], shot["height"], shot["pt_per_px"]
            pts = [[shot["origin_x"] + v[i] / 1000 * w * k, shot["origin_y"] + v[i + 1] / 1000 * h * k]
                   for i in range(0, len(v) - 1, 2) if 0 <= v[i] <= 1000 and 0 <= v[i + 1] <= 1000]
            if not pts or kind == "drag" and len(pts) < 2:
                return None
            at = pts[0]
            if kind == "click":
                at = self.eyes.follow(at, t0)
                if at is None:
                    self.gone += 1
                    return None
                if self._repeats("click", at, t0):
                    return None
                if self._keep_off(at):
                    return None
                await self.hands.act({"op": "click", "x": at[0], "y": at[1], "quick": True})
            elif kind == "move":
                at = self.eyes.follow(at, t0) or at
                await self.hands.act({"op": "hover", "x": at[0], "y": at[1], "quick": True})
            else:
                mid = [sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)]
                now = self.eyes.follow(mid, t0, 0.12)
                if now is None:
                    self.gone += 1
                    return None
                pts = [[q[0] + now[0] - mid[0], q[1] + now[1] - mid[1]] for q in pts]
                if self._keep_off(pts[0]):
                    return None
                await self.hands.act({"op": "drag", "path": pts, "step_us": 1500})
            self._note(kind, at, t0, {"click": "点击", "move": "移到", "drag": "划过"}[kind] + f" ({v[0]:.0f}, {v[1]:.0f})")
        return None

    def _arm(self, rest: str, t0: float, shot: dict) -> None:
        """Do something at the moment a thing gets somewhere."""
        m = re.match(r"\D*([\d.]+)[ ,]+([\d.]+)\D+([\d.]+)[ ,]+([\d.]+)\W*(key\W+(\w+|[^\s\w])|click)", rest, re.I)
        if not m:
            return
        w, h, k = shot["width"], shot["height"], shot["pt_per_px"]
        a, b = ([shot["origin_x"] + float(m[i]) / 1000 * w * k, shot["origin_y"] + float(m[i + 1]) / 1000 * h * k] for i in (1, 3))
        due = self.eyes.arrives(a, t0, b)
        now = time.perf_counter()
        if due is None or not now - 0.03 < due < now + 2.5:
            self.gone += 1
            return
        what = (m[6] or "").lower() if m[5].lower().startswith("key") else "click"
        if ("click" if what == "click" else "key") not in self.use:
            self.kept_off["click" if what == "click" else "key"] += 1
            return
        if what == "click" and self._keep_off(b):
            return
        # The same arrival, seen in several pictures: the newest estimate counts.
        for old in [x for x in self.armed if x[1] == what and abs(x[0] - due) < 0.16]:
            old[2].cancel()
            self.armed.remove(old)
        if any(k2 in ("key", "click") and (w2 == what or what == "click") and abs(when - due) < 0.16 for when, k2, w2, _ in self.did):
            return  # just done

        async def go() -> None:
            await asyncio.sleep(max(0, due - 0.03 - time.perf_counter()))
            self.armed[:] = [x for x in self.armed if x[2] is not asyncio.current_task()]
            if what == "click":
                await self.hands.act({"op": "click", "x": b[0], "y": b[1], "quick": True})
            else:
                await self.hands.act({"op": "key", "combo": what, **self._where()})
            self._note("click" if what == "click" else "key", b if what == "click" else what, t0, f"等它到位再{'点' if what == 'click' else '按 ' + what}")
        self.armed.append((due, what, asyncio.create_task(go())))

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
        """Was this already done, and the picture taken before it could show?"""
        for when, k, w, _ in reversed(self.did):
            if when + 0.12 < t0:
                return False
            if k == kind and (w == what if kind == "key" else math.dist(w, what) < 45):
                return True
        return False

    def _keep_off(self, at: list[float]) -> bool:
        """Is there a control here that the fast hands were not told to press?"""
        name = self._named(at)
        if name:  # what cannot be taken back is not for them at all
            self.log(f"reflex: will not click {name!r}")
            self.stuck = 3
            return True
        for (_, name, _), (x, y, w, h) in self.off_limits.items():
            if abs(at[0] - x) <= w / 2 + 3 and abs(at[1] - y) <= h / 2 + 3:
                self.kept_off[name] += 1
                self.log(f"reflex: not told to press {name!r}, left alone")
                return True
        return False

    def _named(self, at: list[float]) -> str | None:
        """The control here, if pressing it is not for the fast hands (sends, deletes, pays…)."""
        for e in self.front.obs.get("elements") or []:
            if not e.get("off") and abs(e.get("x", 1e9) - at[0]) < 40 and abs(e.get("y", 1e9) - at[1]) < 18 \
                    and e.get("name") and self.front._risky({"op": "press", "id": e.get("id")}):
                return e["name"]
        return None

    def same(self, act: dict) -> bool:
        press = {(e.get("role"), e.get("name")) for e in self.obs.get("elements") or [] if e.get("id") in (act.get("press") or [])}
        return (str(act.get("do") or "") in ("", self.do) and act.get("use", self.use) == self.use
                and ("press" not in act or press == self.may))

    def relocate(self, obs: dict) -> None:
        """What it points at it finds by looking; the controls it must leave
        alone may have moved. One that has come up since counts when it is
        still in the same place at the next look: until then it may be the very
        thing to be caught."""
        if not obs.get("elements"):
            return
        self.obs, there = obs, self._controls(obs)
        for k, v in there.items():
            if k[:2] not in self.may and (k in self.off_limits or self.met.get(k) == v):
                self.off_limits[k] = v
        # Gone only when missing twice: now and then a reading comes back short.
        self.off_limits = {k: v for k, v in self.off_limits.items() if k in there or k in self.met}
        self.met = there

    def report(self) -> str:
        """What the fast hands have been doing, for the strong model."""
        now = time.perf_counter()
        last = [f"{now - when:.1f} 秒前 {label}" for when, _, _, label in list(self.did)[-8:]]
        late = sum(self.ms) / len(self.ms) if self.ms else 0
        return (f"看了 {self.looks} 次，动手 {self.acts} 次（从看到到动手平均 {late / 1000:.1f} 秒），"
                f"{self.gone} 次因为目标已经不在而没动。"
                + (f"没让它做的：{'、'.join(f'{k} ×{n}' for k, n in self.kept_off.most_common(4))}。" if self.kept_off else "")
                + "最近：" + ("；".join(last) or "还没动过手"))


class Repeat:
    """The same click or key at a steady pace, for as long as it is wanted.
    Asking a model before each one leaves pauses of seconds between them."""

    def __init__(self, front, spec: dict, log):
        self.front, self.hands, self.log = front, front.hands, log
        self.act: dict = {}
        self.what, self.every, self.times = "", 0.8, 0
        self.at: list[float] | None = None
        self.who: tuple | None = None  # role and name of the control, to find it again
        self.looks = self.acts = self.gone = self.stuck = 0
        self.last_seen = None
        self.why_not = ""

    def rules(self, act: dict) -> None:
        """Raises ValueError when this is nothing to repeat."""
        do = act.get("do") if isinstance(act.get("do"), dict) else {}
        kind, who = do.get("type"), act.get("who")
        if kind == "click" and do.get("id") is not None:
            # Taken up again later, the numbers are others: go by what it was.
            e = next((e for e in self.front.obs.get("elements") or []
                      if (e.get("id") == do["id"] if not who else [e.get("role"), e.get("name")] == who)), None)
            if not e:
                raise ValueError("没有这个编号")
            self.at, self.who = [float(e["x"]), float(e["y"])], (e.get("role"), e.get("name"))
            self.what = f"点击 {str(e.get('name') or '')[:24] or do['id']}"
        elif kind == "click" and do.get("x") is not None and do.get("y") is not None:
            p = self.front._point({"x": do["x"], "y": do["y"]})
            self.at, self.who, self.what = [p["x"], p["y"]], None, f"点击 位置 ({do['x']}, {do['y']})"
        elif kind == "key" and do.get("combo"):
            self.at, self.who, self.what = None, None, f"按 {do['combo']}"
        else:
            raise ValueError("只能重复点击或按键")
        op = {"op": "press", "id": do.get("id")} if kind == "click" else {"op": "key", "combo": do["combo"]}
        if do.get("irreversible") or act.get("irreversible") or self.front._risky(op):
            raise ValueError("会发送、删除或付款的不能连着重复")
        self.act = {**act, **({"who": list(self.who)} if self.who else {})}
        self.every = min(10.0, max(0.12, float(act.get("every_ms") or 800) / 1000))
        self.times = max(0, int(act.get("times") or 0))

    def same(self, act: dict) -> bool:
        return act.get("do") == self.act.get("do") and (act.get("every_ms") or 800) == (self.act.get("every_ms") or 800)

    def relocate(self, obs: dict) -> None:
        """The page may have moved and its controls been numbered anew."""
        if self.who:
            e = next((e for e in obs.get("elements") or [] if (e.get("role"), e.get("name")) == self.who and not e.get("off")), None)
            if e:
                self.at = [float(e["x"]), float(e["y"])]
                if isinstance(self.act.get("do"), dict):
                    self.act = {**self.act, "do": {**self.act["do"], "id": e["id"]}}

    async def run(self) -> None:
        pid = {"expect_pid": self.front.work_pid} if self.front.work_pid else {}
        looks_like, off, due = None, 0, time.perf_counter()
        while not self.times or self.acts < self.times:
            if self.at:
                now = await self.front._patch({"x": self.at[0], "y": self.at[1]})
                if looks_like and now and self.front._moved(looks_like, now, 40) > len(now) * 0.6:
                    off += 1  # something else is there now
                    if off >= 2:
                        self.stuck = 3
                        return
                else:
                    off = 0
                    r = await self.hands.act({"op": "click", "x": self.at[0], "y": self.at[1], "quick": self.acts > 0})
                    if self.acts == 1:
                        looks_like = now  # as it looks once pressed and pointed at
            else:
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
        return (f"每 {self.every * 1000:.0f} 毫秒一次，已经做了 {self.acts} 次"
                + (f"，共要 {self.times} 次" if self.times else "") + (f"，停在：{self.why_not}" if self.why_not else ""))

    @property
    def do(self) -> str:
        return "重复" + self.what
