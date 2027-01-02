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
from .text_utils import DISALLOWED_HOLD_KEYS, SUBMIT_HOLD_KEYS, clear_scoped_target, extract_numbers, has_ambiguous_scope_guard, has_disallowed_key_whitespace, is_paste_hold, is_paste_with_held, is_quit_combo, is_quit_hold, is_submit_combo, key_triggers_quit_with_held, looks_like_submit_combo, parse_element_id, parse_positive_int, record_scoped_target, resolve_scoped_target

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
    "button", "pushbutton", "togglebutton", "switch", "toggleswitch",
    "link", "menu", "menubar", "popupmenu",
    "menuitem", "checkmenuitem", "radiomenuitem", "menuitemcheckbox", "menuitemradio", "option",
    "tab", "pagetab", "checkbox", "radio", "radiobutton",
    "slider", "scrollbar", "combobox", "disclosuretriangle", "triangle", "icon",
    "textfield", "textarea", "searchfield", "popupbutton", "menubutton", "editbar",
    "entry", "text", "passwordtext", "spinbutton", "listitem", "treeitem", "tablecell",
    "textbox", "searchbox", "editabletext", "documenttext",
})


def _is_control_role(role: str) -> bool:
    low = str(role or "").strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if low.startswith("ax"):
        low = low[2:]
    return low in _CONTROL_ROLES


def _is_interactive_element(e: dict) -> bool:
    if _is_control_role(str(e.get("role") or "")):
        return True
    if e.get("focused") is True or e.get("focusable") is True or e.get("editable") is True:
        return True
    st_toks = set(str(e.get("state") or "").strip().lower().replace(",", " ").split())
    return bool(st_toks & {"focused", "focusable", "editable", "selectable", "checked", "pressed", "selected"})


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
    rest = s[i:].lstrip(" \t:")
    return cmd, rest


def _parse_hold_keys(rest: str) -> list[str]:
    s = str(rest or "").strip()
    if len(s) >= 3 and s[0] == "(" and s[-1] == ")" and s[1].isalnum() and s[-2].isalnum():
        s = s[1:-1].strip()
    if s == ",":
        return [","]
    out: list[str] = []
    # When chord syntax (`+`) is present, preserve literal `,` as a valid key (e.g. `hold a+b+c+,`)!
    chunks = s.split() if "+" in s else s.replace(",", " ").split()
    for chunk in chunks:
        parts = chunk.split("+")
        i = 0
        while i < len(parts):
            tok = parts[i].strip().lower()
            if not tok:
                if i + 1 < len(parts) and parts[i + 1] == "":
                    tok = "+"
                    i += 1
                else:
                    i += 1
                    continue
            if tok not in out:
                out.append(tok)
            i += 1
    return out


def _parse_single_key(rest: str) -> str:
    tok = rest.strip().split()[0] if rest.strip() else ""
    if len(tok) >= 3 and tok[0] == "(" and tok[-1] == ")" and tok[1].isalnum() and tok[-2].isalnum():
        tok = tok[1:-1]
    if len(tok) >= 3 and tok[0] in ("'", '"') and tok[-1] == tok[0]:
        tok = tok[1:-1]
    return tok.lower()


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
        self.may_named: set[tuple] = set()
        self.may_ids: set[int] = set()
        self.may_exact: set[tuple] = set()
        self.off_limits: dict[tuple, list[float]] = {}
        self.met: dict[tuple, list[float]] = {}
        self.kept_off: collections.Counter = collections.Counter()
        self.applied = 0
        self.did: collections.deque = collections.deque(maxlen=60)
        self.held: list[str] = sorted(str(k).strip().lower() for k in getattr(front, "_held_keys", ()) if str(k).strip())
        self.ms: collections.deque = collections.deque(maxlen=20)
        self.looks = self.acts = self.gone = self.stuck = 0
        self.lock = asyncio.Lock()
        self.last_seen: tuple[float, dict] | None = None
        self.fails = 0
        self.why_not = ""
        self.failed_kind = ""
        self.failed_ops: dict[tuple, str] = {}
        self.succeeded_ops: set[tuple] = set()
        self.succeeded_kinds: set[str] = set()
        self.blocked_submit = False
        self.failed_submit_refused = False
        self.blocked_submits: dict[tuple[int, str], bool] = {}
        self._origin_gen: int = getattr(front, "_gen", 0)
        self._origin_lease = getattr(front, "_active_lease", None)
        arb = getattr(front, "arbiter", None)
        self._origin_epoch: int | None = self._origin_lease[1] if self._origin_lease is not None else (arb.epoch if arb is not None else None)
        obs_init = self.obs if isinstance(self.obs, dict) else {}
        if "pid" in obs_init:
            self.auth_pid = int(obs_init.get("pid") or 0)
        elif "app" in obs_init:
            self.auth_pid = 0
        else:
            self.auth_pid = int(getattr(front, "work_pid", 0) or 0)
        self.auth_app = str(obs_init.get("app") or "").strip().lower()
        self._auth_has_pid = "pid" in obs_init
        self._auth_bound = bool(self.auth_pid > 0 or self.auth_app or self._auth_has_pid)

    def rules(self, act: dict) -> None:
        self.do, self.moving = str(act.get("do") or self.do)[:900], bool(act.get("moving"))
        if "use" in act:
            raw_use = act.get("use")
            if isinstance(raw_use, list):
                keys = {"key", "hold"} if {"key", "hold"} & set(map(str, raw_use)) else set()
                self.use = [k for k in WAYS if k in raw_use or k in keys]
                if not self.use:
                    raise ValueError("no supported actions in use")
            else:
                # Explicit malformed `use` (e.g. scalar string "key", null, bool) revokes prior permissions!
                self.use = []
        obs_live_r = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else (self.obs if isinstance(self.obs, dict) else {})
        rebind_auth = ("press" in act) or (not getattr(self, "_auth_bound", False))
        if rebind_auth:
            if obs_live_r:
                self.obs = obs_live_r
            if "pid" in obs_live_r:
                self.auth_pid = int(obs_live_r.get("pid") or 0)
            elif "app" in obs_live_r:
                self.auth_pid = 0
            else:
                self.auth_pid = int(getattr(self.front, "work_pid", 0) or 0)
            self.auth_app = str(obs_live_r.get("app") or "").strip().lower()
            self._auth_has_pid = "pid" in obs_live_r
            self._auth_bound = bool(self.auth_pid > 0 or self.auth_app or self._auth_has_pid)
        elif obs_live_r:
            self.obs = obs_live_r
        if "press" in act:
            raw_press_r = act.get("press")
            if isinstance(raw_press_r, list):
                named = {tuple(x) for x in raw_press_r if isinstance(x, (list, tuple)) and len(x) == 2}
                strict_ids = {
                    pid_v
                    for x in raw_press_r
                    for pid_v, pid_e in (parse_element_id(x, allow_str=False),)
                    if not pid_e and pid_v is not None
                }
                entries = self._control_entries(self.obs)
                self.may_named = set(named)
                self.may_ids = set(strict_ids)
                self.may_exact = {
                    k for k, elem_id, _ in entries
                    if type(elem_id) is int and elem_id in strict_ids
                }
                self.may = self.may_named | {k[:2] for k in self.may_exact}
            else:
                # Explicit malformed `press` (null, bool, scalar) revokes prior authorization!
                self.may_named = set()
                self.may_ids = set()
                self.may_exact = set()
                self.may = set()
        elif not hasattr(self, "may_named"):
            self.may_named = set(getattr(self, "may", ()))
            self.may_ids = set()
            self.may_exact = set()
        foreign_r = (not rebind_auth) and self._foreign_app_now(obs_live_r if obs_live_r else None)
        may_ex_r = set() if foreign_r else self.may_exact
        may_nm_r = set() if foreign_r else self.may_named
        self.act = {**act, "do": self.do, "use": self.use, "press": [list(x) for x in self.may]}
        self.off_limits = {
            k: v
            for k, v in {**self._controls(self.obs), **self.off_limits}.items()
            if k not in may_ex_r and k[:2] not in may_nm_r
        }
        self.stuck = 0

    @staticmethod
    def _control_entries(obs: dict) -> list[tuple[tuple, object, list[float]]]:
        """List every visible interactive control as `((role, name, identity_key), id, [x, y, w, h])`."""
        out: list[tuple[tuple, object, list[float]]] = []
        counts: dict[tuple, int] = {}
        edit_roles = frozenset({
            "textfield", "textarea", "searchfield", "combobox", "entry", "text",
            "passwordtext", "spinbutton", "textbox", "searchbox", "editabletext", "documenttext",
            "editbar", "documentframe", "paragraph", "section", "heading",
        })
        for e in obs.get("elements") or []:
            if not e.get("off") and _is_interactive_element(e) and e.get("x") is not None and e.get("y") is not None:
                rn = (e.get("role"), e.get("name") or "")
                elem_id = e.get("id")
                rl_norm = str(e.get("role") or "").strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                if rl_norm.startswith("ax"):
                    rl_norm = rl_norm[2:]
                val_tok = "" if (rl_norm in edit_roles or e.get("secure")) else str(e.get("value") or "")
                if type(elem_id) is int:
                    ident: object = ("id", elem_id, val_tok) if val_tok else ("id", elem_id)
                else:
                    n = counts.get(rn, 0)
                    counts[rn] = n + 1
                    ident = ("idx", n, val_tok) if val_tok else ("idx", n)
                out.append((
                    (rn[0], rn[1], ident),
                    elem_id,
                    [float(e["x"]), float(e["y"]), float(e.get("w") or 60), float(e.get("h") or 28)],
                ))
        return out

    @staticmethod
    def _controls(obs: dict) -> dict[tuple, list[float]]:
        """Map every visible interactive control `(role, name, index)` -> `[x, y, w, h]`."""
        return {k: rect for k, _, rect in Reflex._control_entries(obs)}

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
            keys = list(self.held)
            if not self._preempted(self._origin_gen, self._origin_lease, self._origin_epoch):
                gen_before = int(getattr(self.front, "_held_gen", 0))
                try:
                    r_rel = await self.hands.act({"op": "hold", "keys": []})
                except Exception:
                    r_rel = {"ok": False}
                if isinstance(r_rel, dict) and (r_rel.get("ok") is False or r_rel.get("error")):
                    # Physical keys may still be held down; NEVER forget `self.held` when release failed!
                    self.front._held_keys = set(getattr(self.front, "_held_keys", ())) | {k.lower() for k in keys}
                    self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
                    self.log(f"reflex: release of {keys} failed; retaining held state")
                    return
                self.held = []
                # NEVER clear `_held_keys` if a newer task/hold updated keyboard ownership while release was in flight!
                if int(getattr(self.front, "_held_gen", 0)) == gen_before and isinstance(getattr(self.front, "_held_keys", None), set):
                    self.front._held_keys.clear()
                    self.front._held_gen = gen_before + 1
            else:
                self.front._held_keys = set(getattr(self.front, "_held_keys", ())) | {k.lower() for k in keys}
                self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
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
            if self._preempted(gen0, lease0, epoch0) or kind not in self.use:
                return None
            if n < self.applied:
                return None
            self.applied = n
            if kind == "hold":
                keys = _parse_hold_keys(rest)
                if {"left", "right"} <= set(keys) or {"up", "down"} <= set(keys):
                    return None
                hold_sig = "+".join(sorted(k.lower() for k in keys))
                hold_op = {"op": "hold", "keys": keys, **(self._where() if keys else {})}
                disp_pid_h, disp_app_h = self._obs_scope(hold_op.get("expect_pid"))
                if any(k.lower() in DISALLOWED_HOLD_KEYS for k in keys) or is_quit_hold(keys, self.held):
                    err_h = (
                        "refused: cmd+q is blocked; use cmd+w to close window/tab"
                        if is_quit_hold(keys, self.held)
                        else "refused: control/submit keys cannot be held"
                    )
                    self.why_not = err_h
                    self.failed_kind = "hold"
                    self.failed_ops[(disp_pid_h, disp_app_h, "hold", hold_sig)] = err_h
                    if any(k.lower() in SUBMIT_HOLD_KEYS for k in keys):
                        self.blocked_submit = True
                        self.failed_submit_refused = True
                        self.blocked_submit_scope = (disp_pid_h, disp_app_h)
                        self.blocked_submits[(disp_pid_h, disp_app_h)] = True
                    self._note("hold", " ".join(keys), t0, f"Hold {'+'.join(keys)} (failed: {err_h})", count_act=False)
                    return None
                if self._foreign_app_now():
                    err_fa_h = "foreground application changed since Reflex authorization"
                    self.why_not = err_fa_h
                    self.failed_kind = "hold"
                    self.failed_ops[(disp_pid_h, disp_app_h, "hold", hold_sig)] = err_fa_h
                    self.kept_off["foreign_app"] += 1
                    return None
                prev_held_r = list(self.held)
                fresh = keys != self.held
                try:
                    r_h = await self.hands.act(hold_op)
                except asyncio.CancelledError:
                    self.held = list(keys)
                    self.front._held_keys = {k.lower() for k in keys}
                    self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
                    if hasattr(self.front, "_s1_hold_gen"):
                        self.front._s1_hold_gen = int(getattr(self.front, "_s1_hold_gen", 0)) + 1
                    if is_paste_hold(keys, prev_held_r):
                        if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                            self.front._unverified_paste_by_pid = {}
                        if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                            self.front._unverified_paste_by_app = {}
                        self.front._last_type_target = record_scoped_target(
                            disp_pid_h,
                            disp_app_h,
                            {"id": None, "unverified": True, "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting"},
                            self.front._unverified_paste_by_pid,
                            self.front._unverified_paste_by_app,
                        )
                        clear_scoped_target(disp_pid_h, disp_app_h, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                    raise
                except Exception as exc:
                    r_h = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "uncertain_execution": True}
                uncertain_hr = isinstance(r_h, dict) and bool(r_h.get("uncertain_execution"))
                if uncertain_hr:
                    self.held = list(keys)
                    self.front._held_keys = {k.lower() for k in keys}
                    self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
                    if hasattr(self.front, "_s1_hold_gen"):
                        self.front._s1_hold_gen = int(getattr(self.front, "_s1_hold_gen", 0)) + 1
                    if is_paste_hold(keys, prev_held_r):
                        if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                            self.front._unverified_paste_by_pid = {}
                        if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                            self.front._unverified_paste_by_app = {}
                        self.front._last_type_target = record_scoped_target(
                            disp_pid_h,
                            disp_app_h,
                            {
                                "id": None,
                                "unverified": True,
                                "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                            },
                            self.front._unverified_paste_by_pid,
                            self.front._unverified_paste_by_app,
                        )
                        clear_scoped_target(disp_pid_h, disp_app_h, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                if isinstance(r_h, dict) and r_h.get("ok") is False:
                    err_h = str(r_h.get("error") or "hold failed")
                    self.why_not = err_h
                    self.failed_kind = "hold"
                    self.failed_ops[(disp_pid_h, disp_app_h, "hold", hold_sig)] = err_h
                    self._note("hold", " ".join(keys), t0, f"Hold {'+'.join(keys)} (failed: {err_h})", count_act=False)
                    return None
                self.held = list(keys)
                self.front._held_keys = {k.lower() for k in keys}
                self.front._held_gen = int(getattr(self.front, "_held_gen", 0)) + 1
                if hasattr(self.front, "_s1_hold_gen"):
                    self.front._s1_hold_gen = int(getattr(self.front, "_s1_hold_gen", 0)) + 1
                if is_paste_hold(keys, prev_held_r):
                    if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                        self.front._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                        self.front._unverified_paste_by_app = {}
                    self.front._last_type_target = record_scoped_target(
                        disp_pid_h,
                        disp_app_h,
                        {
                            "id": None,
                            "unverified": True,
                            "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                        },
                        self.front._unverified_paste_by_pid,
                        self.front._unverified_paste_by_app,
                    )
                    clear_scoped_target(disp_pid_h, disp_app_h, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                self.succeeded_kinds.add("hold")
                self.succeeded_ops.add((disp_pid_h, disp_app_h, "hold", hold_sig))
                self.failed_ops.pop((disp_pid_h, disp_app_h, "hold", hold_sig), None)
                if not self.blocked_submit and not self.failed_ops:
                    self.why_not = ""
                    self.failed_kind = ""
                if fresh:
                    self._note("hold", " ".join(keys), t0, f"Hold {'+'.join(keys)}")
                return keys
            if kind == "key":
                k = _parse_single_key(rest)
                if not k or self._repeats("key", k, t0):
                    return None
                if is_quit_combo(k) or key_triggers_quit_with_held(k, self.held) or key_triggers_quit_with_held(k, getattr(self.front, "_held_keys", ())):
                    err_qk_r = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                    self.why_not = err_qk_r
                    self.failed_kind = "key"
                    self._note("key", k, t0, f"Key {k} (failed: {err_qk_r})", count_act=False)
                    return None
                key_op: dict = {"op": "key", "combo": k, **self._where()}
                obs_rk = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
                if key_op.get("expect_pid"):
                    active_pid_k = int(key_op["expect_pid"])
                elif "pid" in obs_rk:
                    active_pid_k = int(obs_rk.get("pid") or 0)
                elif "app" in obs_rk:
                    active_pid_k = 0
                else:
                    active_pid_k = int(getattr(self.front, "work_pid", 0) or 0)
                active_app_k = str(obs_rk.get("app") or "").strip().lower()
                is_sub_k = is_submit_combo(k)
                looks_sub_k = looks_like_submit_combo(k)
                if is_sub_k and has_ambiguous_scope_guard(
                    active_pid_k,
                    active_app_k,
                    getattr(self.front, "_unverified_paste_by_pid", None),
                    getattr(self.front, "_unverified_paste_by_app", None),
                    getattr(self.front, "_verified_target_by_pid", None),
                    getattr(self.front, "_verified_target_by_app", None),
                ):
                    self.blocked_submit = True
                    self.failed_submit_refused = True
                    self.blocked_submit_scope = (active_pid_k, active_app_k)
                    self.blocked_submits[(active_pid_k, active_app_k)] = True
                    self.why_not = "refused: cannot verify frontmost application before guarded submission"
                    self.failed_kind = "key"
                    self._note("key", k, t0, f"Key {k} (failed: {self.why_not})", count_act=False)
                    return None
                if is_sub_k:
                    lt_rfx = self._resolve_target_for_pid(active_pid_k)
                    if isinstance(lt_rfx, dict):
                        if lt_rfx.get("unverified") or lt_rfx.get("focus_lost"):
                            self.blocked_submit = True
                            self.failed_submit_refused = False
                            self.blocked_submit_scope = (active_pid_k, active_app_k)
                            self.blocked_submits[(active_pid_k, active_app_k)] = self.blocked_submits.get((active_pid_k, active_app_k), False)
                            self.why_not = str(lt_rfx.get("reason") or "cannot verify prior paste before Enter")
                            self.failed_kind = "key"
                            self._note("key", k, t0, f"Key {k} (failed: cannot verify prior paste before Enter)", count_act=False)
                            return None
                        if lt_rfx.get("id") is not None:
                            key_op["expect_focus_id"] = lt_rfx["id"]
                        key_op["expect_focused_type"] = True
                        if isinstance(lt_rfx.get("value"), str) and not lt_rfx.get("secure"):
                            key_op["expect_focus_value"] = lt_rfx["value"]
                            if lt_rfx.get("truncated"):
                                key_op["expect_focus_truncated"] = True
                if self._foreign_app_now():
                    err_fa_k = "foreground application changed since Reflex authorization"
                    self.why_not = err_fa_k
                    self.failed_kind = "key"
                    self.kept_off["foreign_app"] += 1
                    return None
                prev_held_rk = set(self.held) | set(getattr(self.front, "_held_keys", ()) or ())
                try:
                    r = await self.hands.act(key_op)
                except asyncio.CancelledError:
                    if is_paste_with_held(k, prev_held_rk):
                        if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                            self.front._unverified_paste_by_pid = {}
                        if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                            self.front._unverified_paste_by_app = {}
                        self.front._last_type_target = record_scoped_target(
                            active_pid_k,
                            active_app_k,
                            {"id": None, "unverified": True, "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting"},
                            self.front._unverified_paste_by_pid,
                            self.front._unverified_paste_by_app,
                        )
                        clear_scoped_target(active_pid_k, active_app_k, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                    raise
                except Exception as exc:
                    r = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "uncertain_execution": True}
                raw_ex_rk = r.get("executed") if isinstance(r, dict) else None
                exec_mal_rk = isinstance(r, dict) and ("executed" in r) and (type(raw_ex_rk) is not int) and (raw_ex_rk is not None)
                exec_pos_rk = type(raw_ex_rk) is int and raw_ex_rk > 0
                if isinstance(r, dict) and r.get("ok") and "executed" in r:
                    if type(raw_ex_rk) is not int or raw_ex_rk != 1:
                        r = {
                            **r,
                            "ok": False,
                            "error": f"contradictory key execution: executed {raw_ex_rk!r} of 1",
                            "uncertain_execution": True,
                        }
                paste_fired_k = (
                    (isinstance(r, dict) and (bool(r.get("ok")) or exec_pos_rk or exec_mal_rk or bool(r.get("uncertain_execution"))))
                    and is_paste_with_held(k, prev_held_rk)
                )
                if paste_fired_k:
                    if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                        self.front._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                        self.front._unverified_paste_by_app = {}
                    self.front._last_type_target = record_scoped_target(
                        active_pid_k,
                        active_app_k,
                        {
                            "id": None,
                            "unverified": True,
                            "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                        },
                        self.front._unverified_paste_by_pid,
                        self.front._unverified_paste_by_app,
                    )
                    clear_scoped_target(active_pid_k, active_app_k, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                if not r.get("ok"):
                    err_s = str(r.get("error") or "key failed")
                    self.why_not = err_s
                    self.failed_kind = "key"
                    if looks_sub_k:
                        self.blocked_submit = True
                        is_ref_k = "refused:" in err_s
                        self.failed_submit_refused = is_ref_k
                        self.blocked_submit_scope = (active_pid_k, active_app_k)
                        self.blocked_submits[(active_pid_k, active_app_k)] = self.blocked_submits.get((active_pid_k, active_app_k), False) or is_ref_k
                    else:
                        self.failed_ops[(active_pid_k, active_app_k, "key", k.lower())] = err_s
                    self._note("key", k, t0, f"Key {k} (failed: {err_s})", count_act=False)
                    return None
                self.succeeded_kinds.add("key")
                self.succeeded_ops.add((active_pid_k, active_app_k, "key", k.lower()))
                self.failed_ops.pop((active_pid_k, active_app_k, "key", k.lower()), None)
                if is_sub_k and not paste_fired_k:
                    for b_sc in list(self.blocked_submits):
                        b_pid, b_app = b_sc
                        if (active_pid_k > 0 and b_pid == active_pid_k and (not b_app or not active_app_k or b_app == active_app_k)) or (
                            active_pid_k == 0 and b_pid == 0 and b_app == active_app_k
                        ):
                            self.blocked_submits.pop(b_sc, None)
                    self.blocked_submit = bool(self.blocked_submits)
                    self.failed_submit_refused = any(self.blocked_submits.values())
                    if not self.blocked_submit and not self.failed_ops:
                        self.why_not = ""
                        self.failed_kind = ""
                    self.front._last_type_target = None
                    clear_scoped_target(active_pid_k, active_app_k, getattr(self.front, "_unverified_paste_by_pid", None), getattr(self.front, "_unverified_paste_by_app", None))
                    clear_scoped_target(active_pid_k, active_app_k, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                    clr_fn = getattr(self.front, "_clear_submit_unmet", None)
                    if callable(clr_fn):
                        clr_fn((active_pid_k, active_app_k))
                elif not self.blocked_submit and not self.failed_ops:
                    self.why_not = ""
                    self.failed_kind = ""
                self._note("key", k, t0, f"Key {k}")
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
            act_res: dict | None = None
            disp_pid_p = 0
            disp_app_p = ""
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
                if self._preempted(gen0, lease0, epoch0) or kind not in self.use or self._keep_off(at) or self._foreign_app_now():
                    if self._foreign_app_now():
                        self.why_not = "foreground application changed since Reflex authorization"
                        self.failed_kind = kind
                        self.kept_off["foreign_app"] += 1
                    return None
                disp_pid_p, disp_app_p = self._obs_scope()
                try:
                    act_res = await self.hands.act({"op": "click", "x": at[0], "y": at[1], "quick": True, **self._where()})
                except Exception as exc:
                    act_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            elif kind == "move":
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if self._preempted(gen0, lease0, epoch0) or kind not in self.use or self._foreign_app_now():
                    if self._foreign_app_now():
                        self.why_not = "foreground application changed since Reflex authorization"
                        self.failed_kind = kind
                        self.kept_off["foreign_app"] += 1
                    return None
                disp_pid_p, disp_app_p = self._obs_scope()
                try:
                    act_res = await self.hands.act({"op": "hover", "x": at[0], "y": at[1], "quick": True, **self._where()})
                except Exception as exc:
                    act_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            else:
                if self._keep_off(at):
                    return None
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if self._preempted(gen0, lease0, epoch0) or kind not in self.use or self._keep_off(at) or self._foreign_app_now():
                    if self._foreign_app_now():
                        self.why_not = "foreground application changed since Reflex authorization"
                        self.failed_kind = kind
                        self.kept_off["foreign_app"] += 1
                    return None
                disp_pid_p, disp_app_p = self._obs_scope()
                try:
                    act_res = await self.hands.act({"op": "drag", "path": pts, "step_us": 1500, **self._where()})
                except Exception as exc:
                    act_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if kind == "drag":
                op_sig: tuple = tuple((float(p[0]), float(p[1])) for p in pts)
            else:
                op_sig = (float(at[0]), float(at[1]))
            if isinstance(act_res, dict) and act_res.get("ok") is False:
                err_p = str(act_res.get("error") or f"{kind} failed")
                self.why_not = err_p
                self.failed_kind = kind
                self.failed_ops[(disp_pid_p, disp_app_p, kind, op_sig)] = err_p
                self._note(kind, at, t0, f"{kind.capitalize()} ({v[0]:.0f}, {v[1]:.0f}) (failed: {err_p})", count_act=False)
                return None
            # Each succeeded `(pid, app, kind, exact_target)` clears ONLY its own exact target failure!
            self.succeeded_kinds.add(kind)
            self.succeeded_ops.add((disp_pid_p, disp_app_p, kind, op_sig))
            self.failed_ops.pop((disp_pid_p, disp_app_p, kind, op_sig), None)
            if not self.blocked_submit and not self.failed_ops:
                self.why_not = ""
                self.failed_kind = ""
            self._note(kind, at, t0, {"click": "Click", "move": "Move", "drag": "Drag"}[kind] + f" ({v[0]:.0f}, {v[1]:.0f})")
        return None

    def _resolve_target_for_pid(self, active_pid: int) -> dict | None:
        cur = getattr(self.front, "_last_type_target", None)
        app_low = str((getattr(self.front, "obs", None) or {}).get("app") or "").strip().lower()
        paste_hit = resolve_scoped_target(
            active_pid,
            app_low,
            getattr(self.front, "_unverified_paste_by_pid", None),
            getattr(self.front, "_unverified_paste_by_app", None),
        )
        if paste_hit is not None:
            return paste_hit
        vt_hit = resolve_scoped_target(
            active_pid,
            app_low,
            getattr(self.front, "_verified_target_by_pid", None),
            getattr(self.front, "_verified_target_by_app", None),
        )
        if vt_hit is not None:
            return vt_hit
        if isinstance(cur, dict):
            cur_pid = int(cur.get("pid") or 0)
            cur_app = str(cur.get("app") or "").strip().lower()
            if active_pid > 0 and cur_pid == active_pid:
                return cur
            if active_pid == 0 and (cur_pid == 0 or (app_low and cur_app == app_low)):
                return cur
            if active_pid > 0 and cur_pid == 0 and (not cur_app or cur_app == app_low):
                return cur
        return None

    def _obs_scope(self, explicit_pid: Any = None) -> tuple[int, str]:
        obs = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
        if explicit_pid:
            pid = int(explicit_pid)
        elif "pid" in obs:
            pid = int(obs.get("pid") or 0)
        elif "app" in obs:
            pid = 0
        else:
            pid = int(getattr(self.front, "work_pid", 0) or 0)
        app = str(obs.get("app") or "").strip().lower()
        return pid, app

    def _foreign_app_now(self, obs_override: dict | None = None) -> bool:
        obs_cur = (
            obs_override
            if isinstance(obs_override, dict)
            else (getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {})
        )
        if "pid" in obs_cur:
            cur_pid = int(obs_cur.get("pid") or 0)
        elif "app" in obs_cur:
            cur_pid = 0
        else:
            cur_pid = int(getattr(self.front, "work_pid", 0) or 0)
        cur_app = str(obs_cur.get("app") or "").strip().lower()
        auth_pid = int(getattr(self, "auth_pid", 0) or 0)
        auth_app = str(getattr(self, "auth_app", "") or "").strip().lower()
        if auth_pid > 0:
            if cur_pid > 0 and cur_pid != auth_pid:
                return True
            if cur_pid == 0 and (not auth_app or cur_app != auth_app):
                return True
            if auth_app and cur_app and cur_app != auth_app:
                return True
            return False
        if auth_app:
            if cur_app != auth_app:
                return True
            if cur_pid > 0:
                return True
        elif getattr(self, "_auth_has_pid", False) and cur_pid > 0:
            return True
        return False

    def _where(self) -> dict:
        auth_pid = int(getattr(self, "auth_pid", 0) or 0)
        if auth_pid > 0:
            return {"expect_pid": auth_pid}
        pid, _ = self._obs_scope()
        return {"expect_pid": pid} if pid else {}

    def _note(self, kind: str, what, t0: float, label: str, *, count_act: bool = True) -> None:
        now = time.perf_counter()
        if count_act:
            self.did.append((now, kind, what, label))
            self.acts += 1
            self.front.t_last_act = now
        self.ms.append((now - t0) * 1000)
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
        press_same = True
        if "press" in act:
            raw_press = act.get("press")
            if not isinstance(raw_press, list):
                press_same = False
            else:
                named_p: set[tuple] = set()
                strict_ids_p: set[int] = set()
                valid_all = True
                for x in raw_press:
                    if isinstance(x, (list, tuple)) and len(x) == 2:
                        named_p.add(tuple(x))
                    else:
                        pid_v, pid_e = parse_element_id(x, allow_str=False)
                        if pid_e or pid_v is None:
                            valid_all = False
                            break
                        strict_ids_p.add(pid_v)
                if not valid_all:
                    press_same = False
                else:
                    press_same = (
                        named_p == getattr(self, "may_named", set())
                        and strict_ids_p == getattr(self, "may_ids", set())
                    )
        return (
            str(act.get("do") or "") in ("", self.do)
            and bool(act.get("moving")) == self.moving
            and act.get("use", self.use) == self.use
            and press_same
        )

    def relocate(self, obs: dict) -> None:
        foreign_app = self._foreign_app_now(obs)
        if not obs.get("elements"):
            if foreign_app:
                self.obs = obs
                self.why_not = "foreground application changed since Reflex authorization"
            return
        self.obs, there = obs, self._controls(obs)
        may_exact = set() if foreign_app else getattr(self, "may_exact", set())
        may_named = set() if foreign_app else getattr(self, "may_named", set(self.may))
        # Immediately deny ANY unauthorized control on the VERY FIRST relocation (no 2-observation grace window)!
        for k, v in there.items():
            if k not in may_exact and k[:2] not in may_named:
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
        self.elem_id: int | None = None
        self.looks = self.acts = self.gone = self.stuck = 0
        self.last_seen = None
        self.why_not = ""
        self.blocked_submit = False
        self.failed_submit_refused = False
        self.auth_pid = 0
        self.auth_app = ""

    def rules(self, act: dict) -> None:
        obs_auth = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
        if "pid" in obs_auth:
            self.auth_pid = int(obs_auth.get("pid") or 0)
        elif "app" in obs_auth:
            self.auth_pid = 0
        else:
            self.auth_pid = int(getattr(self.front, "work_pid", 0) or 0)
        self.auth_app = str(obs_auth.get("app") or "").strip().lower()
        do = act.get("do") if isinstance(act.get("do"), dict) else {}
        kind, who = do.get("type"), act.get("who")
        if kind == "click" and "id" in do:
            rep_eid, rep_eid_err = parse_element_id(do.get("id"), allow_str=False)
            if rep_eid_err or rep_eid is None:
                raise ValueError(rep_eid_err or "invalid element id")
            e = next(
                (
                    e
                    for e in self.front.obs.get("elements") or []
                    if type(e.get("id")) is int
                    and e.get("id") == rep_eid
                    and not e.get("off")
                    and (not who or [e.get("role"), e.get("name")] == who)
                ),
                None,
            )
            if not e:
                raise ValueError("unknown or offscreen element id")
            do = {**do, "id": rep_eid}
            act = {**act, "do": do}
            self.at, self.who, self.elem_id = [float(e["x"]), float(e["y"])], (e.get("role"), e.get("name")), rep_eid
            self.who_val = "" if e.get("secure") else str(e.get("value") or "")
            self.what = f"Click {str(e.get('name') or '')[:24] or rep_eid}"
        elif kind == "click" and do.get("x") is not None and do.get("y") is not None:
            p = self.front._point({"x": do["x"], "y": do["y"]})
            self.at, self.who, self.elem_id, self.what = [p["x"], p["y"]], None, None, f"Click point ({do['x']}, {do['y']})"
        elif kind == "key" and do.get("combo"):
            raw_rep_combo = str(do["combo"])
            if has_disallowed_key_whitespace(raw_rep_combo):
                raise ValueError(f"invalid key combo: {raw_rep_combo!r}")
            if is_quit_combo(raw_rep_combo.strip(" \t")):
                raise ValueError("refused: cmd+q is blocked; use cmd+w to close window/tab")
            self.at, self.who, self.elem_id, self.what = None, None, None, f"Key {raw_rep_combo}"
        else:
            raise ValueError("repeat only supports click or key")
        if do.get("irreversible") is not False or act.get("irreversible") is True:
            raise ValueError("irreversible or unverified actions cannot be repeated")
        self.act = {**act, **({"who": list(self.who)} if self.who else {})}
        ev_val, ev_err = parse_positive_int(
            act.get("every_ms"),
            present=("every_ms" in act),
            default=800,
            min_val=1,
            max_val=60000,
            field="every_ms",
        )
        if ev_err or ev_val is None:
            raise ValueError(ev_err or "invalid every_ms")
        self.every_ms = ev_val
        self.every = min(10.0, max(0.12, float(self.every_ms) / 1000))
        if "times" in act:
            t_val, t_err = parse_positive_int(
                act.get("times"),
                present=True,
                default=0,
                min_val=1,
                max_val=1000,
                field="times",
            )
            if t_err or t_val is None:
                raise ValueError(t_err or "invalid times")
            self.times = t_val
        else:
            self.times = 0

    def same(self, act: dict) -> bool:
        nxt_do = act.get("do")
        cur_do = self.act.get("do")
        if not isinstance(nxt_do, dict) or not isinstance(cur_do, dict):
            return False
        # Strictly reject Boolean/float/non-int ID aliasing (`True == 1` / `1.0 == 1` in Python!).
        if "id" in nxt_do:
            nid, nerr = parse_element_id(nxt_do.get("id"), allow_str=False)
            if nerr or nid is None:
                return False
            if cur_do.get("id") != nid or type(cur_do.get("id")) is not int:
                return False
        t_val, t_err = parse_positive_int(
            act.get("times"),
            present=("times" in act),
            default=0,
            min_val=1,
            max_val=1000,
            field="times",
        )
        ev_val, ev_err = parse_positive_int(
            act.get("every_ms"),
            present=("every_ms" in act),
            default=800,
            min_val=1,
            max_val=60000,
            field="every_ms",
        )
        if t_err or ev_err:
            return False
        return (
            nxt_do == cur_do
            and ev_val == self.every_ms
            and t_val == self.times
        )

    def _is_foreign_obs(self, obs_o: dict | None = None) -> bool:
        obs_c = (
            obs_o
            if isinstance(obs_o, dict)
            else (getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {})
        )
        if "pid" in obs_c:
            cur_pid = int(obs_c.get("pid") or 0)
        elif "app" in obs_c:
            cur_pid = 0
        else:
            cur_pid = int(getattr(self.front, "work_pid", 0) or 0)
        cur_app = str(obs_c.get("app") or "").strip().lower()
        auth_pid = int(getattr(self, "auth_pid", 0) or 0)
        auth_app = str(getattr(self, "auth_app", "") or "").strip().lower()
        if auth_pid > 0:
            if cur_pid > 0 and cur_pid != auth_pid:
                return True
            if cur_pid == 0 and (not auth_app or cur_app != auth_app):
                return True
            if auth_app and cur_app and cur_app != auth_app:
                return True
            return False
        if auth_app:
            if cur_app != auth_app:
                return True
            if cur_pid > 0:
                return True
        elif getattr(self, "_auth_has_pid", False) and cur_pid > 0:
            return True
        return False

    def relocate(self, obs: dict) -> None:
        if self._is_foreign_obs(obs):
            self.at = None
            self.why_not = "foreground application changed since Repeat authorization"
            self.stuck = 3
            return
        els = obs.get("elements") or []
        if not els:
            if self.elem_id is not None or self.who is not None:
                self.at = None
                self.why_not = "target element disappeared"
                self.stuck = 3
            return
        if self.elem_id is not None:
            # Preserve exact explicit element identity (including non-empty value); never silently jump to a sibling OR keep stale coords if it vanished/changed/went offscreen!
            want_val = str(getattr(self, "who_val", "") or "")
            e = next(
                (
                    el for el in els
                    if type(el.get("id")) is int
                    and el.get("id") == self.elem_id
                    and not el.get("off")
                    and (not self.who or (el.get("role"), el.get("name")) == self.who)
                    and ("" if el.get("secure") else str(el.get("value") or "")) == want_val
                ),
                None,
            )
            if e:
                self.at = [float(e["x"]), float(e["y"])]
                if isinstance(self.act.get("do"), dict):
                    self.act = {**self.act, "do": {**self.act["do"], "id": e["id"]}}
            else:
                self.at = None
                self.why_not = "target element disappeared, changed identity, or moved offscreen"
                self.stuck = 3
            return
        if self.who:
            matches = [el for el in els if (el.get("role"), el.get("name")) == self.who and not el.get("off")]
            if len(matches) == 1:
                e = matches[0]
                self.at = [float(e["x"]), float(e["y"])]
                if isinstance(self.act.get("do"), dict):
                    self.act = {**self.act, "do": {**self.act["do"], "id": e["id"]}}
            else:
                self.at = None
                self.why_not = "target element disappeared or became ambiguous"
                self.stuck = 3

    async def run(self) -> None:
        obs_r0 = getattr(self.front, "obs", None) if isinstance(getattr(self.front, "obs", None), dict) else {}
        if "pid" in obs_r0:
            eff_pid = int(obs_r0.get("pid") or 0)
        elif "app" in obs_r0:
            eff_pid = 0
        else:
            eff_pid = int(getattr(self.front, "work_pid", 0) or 0)
        eff_app = str(obs_r0.get("app") or "").strip().lower()
        auth_pid_run = int(getattr(self, "auth_pid", 0) or 0)
        if self._is_foreign_obs(obs_r0):
            self.at = None
            self.why_not = "foreground application changed since Repeat authorization"
            self.stuck = 3
            return
        self.dispatched_scope: tuple[int, str] = (eff_pid, eff_app)
        pid_val = auth_pid_run if auth_pid_run > 0 else eff_pid
        pid = {"expect_pid": pid_val} if pid_val else {}
        # Snapshot target guard for the entire Repeat batch so EVERY repeated Return (e.g. Return x2)
        # retains verified field/value guards AND catches PID 0 <-> positive PID app paste locks!
        pinned_lt_rep: dict | None = None
        paste_rep = resolve_scoped_target(
            eff_pid,
            eff_app,
            getattr(self.front, "_unverified_paste_by_pid", None),
            getattr(self.front, "_unverified_paste_by_app", None),
        )
        vt_rep = resolve_scoped_target(
            eff_pid,
            eff_app,
            getattr(self.front, "_verified_target_by_pid", None),
            getattr(self.front, "_verified_target_by_app", None),
        )
        cur_lt0 = getattr(self.front, "_last_type_target", None)
        if paste_rep is not None:
            pinned_lt_rep = dict(paste_rep)
        elif vt_rep is not None:
            pinned_lt_rep = dict(vt_rep)
        elif isinstance(cur_lt0, dict):
            lt_pid0 = int(cur_lt0.get("pid") or 0)
            lt_app0 = str(cur_lt0.get("app") or "").strip().lower()
            if (eff_pid > 0 and lt_pid0 == eff_pid) or (eff_pid == 0 and (lt_pid0 == 0 or (eff_app and lt_app0 == eff_app))) or (eff_pid > 0 and lt_pid0 == 0 and (not lt_app0 or lt_app0 == eff_app)):
                pinned_lt_rep = dict(cur_lt0)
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

        while (not self.times or self.acts < self.times) and self.stuck < 3:
            while gate is not None and not gate.is_set():
                await gate.wait()
            if _preempted() or self.stuck >= 3:
                return
            is_click_repeat = isinstance(self.act.get("do"), dict) and self.act["do"].get("type") == "click"
            if self._is_foreign_obs():
                self.at = None
                self.why_not = "foreground application changed since Repeat authorization"
                self.stuck = 3
                return
            if is_click_repeat:
                if not self.at:
                    self.stuck = 3
                    return
                now = await self.front._patch({"x": self.at[0], "y": self.at[1]})
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if self._is_foreign_obs():
                    self.at = None
                    self.why_not = "foreground application changed since Repeat authorization"
                    self.stuck = 3
                    return
                if _preempted() or self.stuck >= 3 or not self.at:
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
                    if self._is_foreign_obs():
                        self.at = None
                        self.why_not = "foreground application changed since Repeat authorization"
                        self.stuck = 3
                        return
                    if _preempted() or self.stuck >= 3 or not self.at:
                        return
                    try:
                        r = await self.hands.act({"op": "click", "x": self.at[0], "y": self.at[1], "quick": self.acts > 0, **pid})
                    except Exception as exc:
                        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    if self.acts == 1:
                        looks_like = now
            else:
                while gate is not None and not gate.is_set():
                    await gate.wait()
                if self._is_foreign_obs():
                    self.why_not = "foreground application changed since Repeat authorization"
                    self.stuck = 3
                    return
                if _preempted() or self.stuck >= 3:
                    return
                combo_rep = str(self.act["do"]["combo"] or "")
                prev_held_rep = set(getattr(self.front, "_held_keys", ()) or ())
                if key_triggers_quit_with_held(combo_rep, prev_held_rep):
                    self.why_not = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                    self.stuck = 3
                    return
                rep_op: dict = {"op": "key", "combo": combo_rep, **pid}
                is_sub_rep = is_submit_combo(combo_rep)
                if is_sub_rep and has_ambiguous_scope_guard(
                    eff_pid,
                    eff_app,
                    getattr(self.front, "_unverified_paste_by_pid", None),
                    getattr(self.front, "_unverified_paste_by_app", None),
                    getattr(self.front, "_verified_target_by_pid", None),
                    getattr(self.front, "_verified_target_by_app", None),
                ):
                    self.blocked_submit = True
                    self.failed_submit_refused = True
                    self.why_not = "refused: cannot verify frontmost application before guarded submission"
                    self.stuck = 3
                    return
                if is_sub_rep:
                    lt_rep = pinned_lt_rep
                    if isinstance(lt_rep, dict):
                        if lt_rep.get("unverified") or lt_rep.get("focus_lost"):
                            self.blocked_submit = True
                            self.failed_submit_refused = False
                            self.why_not = str(lt_rep.get("reason") or "cannot verify prior paste before Enter")
                            self.stuck = 3
                            return
                        if lt_rep.get("id") is not None:
                            rep_op["expect_focus_id"] = lt_rep["id"]
                        rep_op["expect_focused_type"] = True
                        if isinstance(lt_rep.get("value"), str) and not lt_rep.get("secure"):
                            rep_op["expect_focus_value"] = lt_rep["value"]
                            if lt_rep.get("truncated"):
                                rep_op["expect_focus_truncated"] = True
                try:
                    r = await self.hands.act(rep_op)
                except asyncio.CancelledError:
                    if is_paste_with_held(combo_rep, prev_held_rep):
                        if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                            self.front._unverified_paste_by_pid = {}
                        if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                            self.front._unverified_paste_by_app = {}
                        self.front._last_type_target = record_scoped_target(
                            eff_pid,
                            eff_app,
                            {"id": None, "unverified": True, "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting"},
                            self.front._unverified_paste_by_pid,
                            self.front._unverified_paste_by_app,
                        )
                        clear_scoped_target(eff_pid, eff_app, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                    raise
                except Exception as exc:
                    r = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "uncertain_execution": True}
                exec_rep_raw = r.get("executed") if isinstance(r, dict) else None
                exec_rep_malformed = isinstance(r, dict) and ("executed" in r) and (type(exec_rep_raw) is not int) and (exec_rep_raw is not None)
                exec_rep_pos = (type(exec_rep_raw) is int and exec_rep_raw > 0)
                if isinstance(r, dict) and r.get("ok") and "executed" in r:
                    req_t_rep = rep_op.get("times", 1)
                    req_t_rep_i = req_t_rep if (type(req_t_rep) is int and req_t_rep >= 1) else 1
                    if type(exec_rep_raw) is not int or exec_rep_raw != req_t_rep_i:
                        r = {**r, "ok": False, "error": f"contradictory key execution: executed {exec_rep_raw!r} of {req_t_rep_i}", "uncertain_execution": True}
                if (
                    (isinstance(r, dict) and (r.get("ok") or exec_rep_pos or exec_rep_malformed or bool(r.get("uncertain_execution"))))
                    and is_paste_with_held(combo_rep, prev_held_rep)
                ):
                    if not isinstance(getattr(self.front, "_unverified_paste_by_pid", None), dict):
                        self.front._unverified_paste_by_pid = {}
                    if not isinstance(getattr(self.front, "_unverified_paste_by_app", None), dict):
                        self.front._unverified_paste_by_app = {}
                    paste_lock_r = record_scoped_target(
                        eff_pid,
                        eff_app,
                        {
                            "id": None,
                            "unverified": True,
                            "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                        },
                        self.front._unverified_paste_by_pid,
                        self.front._unverified_paste_by_app,
                    )
                    clear_scoped_target(eff_pid, eff_app, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))
                    pinned_lt_rep = dict(paste_lock_r)
                    self.front._last_type_target = paste_lock_r
            if not off:
                if not r.get("ok"):
                    err_r = str(r.get("error") or "failed")
                    self.why_not = err_r
                    if not self.at:
                        combo_fail = str(self.act["do"].get("combo") or "")
                        if looks_like_submit_combo(combo_fail):
                            self.blocked_submit = True
                            self.failed_submit_refused = "refused:" in err_r
                    self.stuck = 3
                    return
                self.acts += 1
                self.front.t_last_act = time.perf_counter()
                if self.acts <= 3 or self.acts % 10 == 0:
                    self.log(f"repeat: {self.what}, {self.acts}")
            due = max(due + self.every, time.perf_counter() + 0.05)
            await asyncio.sleep(due - time.perf_counter())
        # Clear verified target only after the entire Repeat batch completes cleanly.
        if not self.at and self.acts > 0 and is_submit_combo(str(self.act["do"].get("combo") or "")):
            self.front._last_type_target = None
            clear_scoped_target(eff_pid, eff_app, getattr(self.front, "_unverified_paste_by_pid", None), getattr(self.front, "_unverified_paste_by_app", None))
            clear_scoped_target(eff_pid, eff_app, getattr(self.front, "_verified_target_by_pid", None), getattr(self.front, "_verified_target_by_app", None))

    def report(self) -> str:
        return (
            f"Every {self.every * 1000:.0f} ms, executed {self.acts} times"
            + (f" of {self.times}" if self.times else "")
            + (f", stopped: {self.why_not}" if self.why_not else "")
        )

    @property
    def do(self) -> str:
        return "Repeat " + self.what
