"""Core observation formatter, action narrator, semantic intent helper, and standalone agent loop.

All natural-language intent classification uses `SemanticGate` (zero regex rules).
Conversation history is carried structurally so follow-up revisions and corrections
resolve naturally against recent actions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import subprocess
import time

from .hands import Hands
from .llm import LLM
from .semantic_gate import SemanticGate, _strict_bool
from .text_utils import FieldEditLedger, canonical_int_hint, clear_scoped_target, editable_element_ids, editable_element_values, has_ambiguous_scope_guard, has_disallowed_key_whitespace, is_paste_combo, is_paste_hold, is_paste_with_held, is_quit_combo, is_quit_hold, is_submit_combo, key_triggers_quit_with_held, looks_like_submit_combo, parse_element_id, parse_positive_int, parse_strict_int, record_scoped_target, resolve_scoped_target, text_triggers_paste_with_held, text_triggers_quit_with_held

SYSTEM = """You are Glide, a fast and reliable computer-use assistant operating this desktop.
When voice input is enabled in this session, user voice is transcribed live via streaming ASR; never claim you lack a microphone when answering transcribed speech, and never claim voice input is active if voice is disabled in the current configuration.
On each step you receive the current screenshot, frontmost application, numbered accessibility
elements (coordinates match screenshot pixels), running apps, and recent task history.
Reply ONLY with a single raw JSON object (no prose, no markdown fences):

{"plan": "brief step summary", "actions": [...], "done": false, "say": ""}

Supported actions (executed in order):
- {"op":"open","app":"AppName"}  Activate or launch an application by its display name
- {"op":"press","id":12}  Click/press a numbered UI element (prefer element ids when listed)
- {"op":"click","x":430,"y":150}  Click screenshot pixel coordinates (add "double":true for double-click)
- {"op":"type","id":7,"text":"content","enter":true}  Focus input field and enter text ("replace":true clears existing text)
- {"op":"type","text":"content"}  Enter text at the current cursor focus
- {"op":"key","combo":"cmd+k"}  Keyboard shortcut or key (e.g. cmd+k, cmd+f, return, esc, cmd+l, cmd+n, cmd+z)
- {"op":"right","id":12}  Right-click an element to open its context menu
- {"op":"scroll","id":3,"dy":-5}  Scroll at an element (negative dy scrolls down)
- {"op":"wait","ms":500}  Wait briefly for UI transition
- {"op":"capture_window","app":"Safari"}  Copy a window screenshot to the clipboard
- {"op":"look"}  Request a higher-resolution visual look when the current view is unclear

Principles:
1. Batch independent actions on the current screen into one reply to minimize roundtrips; stop before steps that depend on new UI appearing.
2. When the task is finished or the user asks a question answerable directly from screen/knowledge, set done=true and put a concise reply in say (match the user's language).
3. Resolve follow-up corrections or revisions using recent task history and the live screen.
4. Speech transcripts may contain homophone errors; match proper nouns against on-screen labels.
5. Do not quit apps, close unrelated windows, or delete files unless explicitly requested.
6. If the utterance is clearly not directed at the assistant, return actions=[], done=true, say=""."""


def obs_slot_id(obs: dict | None, eid: Any) -> tuple:
    """Scope element-ID edit slots by observed `(pid, app)` so reused IDs across apps never collide."""
    if isinstance(obs, dict):
        pid = int(obs.get("pid") or 0)
        app = str(obs.get("app") or "")
        if pid or app:
            return ("id", pid, app, eid)
    return ("id", eid)


def obs_slot_xy(obs: dict | None, x: float, y: float) -> tuple:
    """Scope coordinate focus slots by observed `(pid, app)`."""
    rx, ry = round(float(x)), round(float(y))
    if isinstance(obs, dict):
        pid = int(obs.get("pid") or 0)
        app = str(obs.get("app") or "")
        if pid or app:
            return ("xy", pid, app, rx, ry)
    return ("xy", rx, ry)


def obs_focus_slot(obs: dict | None, focus_slot: tuple, focus_gen: int) -> tuple[tuple, int]:
    """Scope ALL focus slots (including ID-less `init`/`moved`) to `(pid, app)` so apps NEVER share slots."""
    if isinstance(obs, dict) and isinstance(focus_slot, tuple) and focus_slot:
        pid = int(obs.get("pid") or 0)
        app = str(obs.get("app") or "")
        if pid or app:
            kind = focus_slot[0]
            if kind in ("init", "moved") and len(focus_slot) == 2:
                return (kind, pid, app, focus_slot[1]), focus_gen
            if len(focus_slot) in (4, 5) and kind in ("id", "xy", "init", "moved"):
                if (focus_slot[1], focus_slot[2]) != (pid, app):
                    focus_gen += 1
                    return ("moved", pid, app, focus_gen), focus_gen
    return focus_slot, focus_gen


def fmt_obs(
    obs: dict,
    shot: dict | None = None,
    limit_chars: int = 9000,
    scaled: bool = False,
    compact_header: bool = False,
) -> str:
    """Format accessibility observation and window metadata on the screenshot coordinate scale."""
    def _safe_pos(v: Any, default: float) -> float:
        if type(v) is bool or not isinstance(v, (int, float)):
            return default
        try:
            fv = float(v)
        except (ValueError, TypeError, OverflowError):
            return default
        return fv if (math.isfinite(fv) and fv > 0.0) else default

    def _safe_origin(v: Any) -> float:
        if type(v) is bool or not isinstance(v, (int, float)):
            return 0.0
        try:
            fv = float(v)
        except (ValueError, TypeError, OverflowError):
            return 0.0
        return fv if math.isfinite(fv) else 0.0

    k = _safe_pos((shot or {}).get("pt_per_px"), 1.0)
    k = k if (math.isfinite(k) and k >= 1e-9) else 1.0
    if shot and scaled:
        sw = _safe_pos(shot.get("width"), 0.0)
        sh = _safe_pos(shot.get("height"), 0.0)
        kx_raw = (k * sw / 1000.0) if sw > 0.0 else k
        ky_raw = (k * sh / 1000.0) if sh > 0.0 else k
        kx = kx_raw if (math.isfinite(kx_raw) and kx_raw >= 1e-9) else k
        ky = ky_raw if (math.isfinite(ky_raw) and ky_raw >= 1e-9) else k
    else:
        kx, ky = k, k
    ox = _safe_origin(shot.get("origin_x")) if isinstance(shot, dict) else 0.0
    oy = _safe_origin(shot.get("origin_y")) if isinstance(shot, dict) else 0.0
    vis_wins = obs.get("visible_windows") or []
    vis_line = ""
    if isinstance(vis_wins, list) and vis_wins:
        win_bits = []
        for w in vis_wins[:6]:
            if not isinstance(w, dict):
                continue
            wapp = str(w.get("app") or "").strip()
            wtit = str(w.get("title") or "").strip()
            if not wapp:
                continue
            win_bits.append(f'{wapp} ({json.dumps(wtit, ensure_ascii=False)})' if wtit else wapp)
        if win_bits:
            vis_line = (
                "Other visible windows on screen: "
                + "; ".join(win_bits)
                + " (visible in full-display screenshot; use read_app to read full text without switching focus)"
            )
    if compact_header:
        lines = [
            f"Front app: {obs.get('app')} ({obs.get('bundle')}) | Window: {obs.get('window') or '-'}",
            *([vis_line] if vis_line else []),
            "Elements (id role name [value] @center):",
        ]
    else:
        now = time.localtime()
        weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
        lines = [
            f"Time: {time.strftime('%Y-%m-%d %H:%M', now)} ({weekdays[now.tm_wday]})",
            f"Front app: {obs.get('app')} ({obs.get('bundle')}) | Window: {obs.get('window') or '-'}",
            *([vis_line] if vis_line else []),
            "Running apps: " + ", ".join(obs.get("apps", [])[:30]),
            "Elements (id role name [value] @center):",
        ]
    web_page = any(e.get("web") for e in obs.get("elements", []))
    if web_page:
        lines[-1] += "  [AppChrome] marks browser/app chrome controls; remaining items are inside page content."
    raw_elems = [e for e in (obs.get("elements") or []) if isinstance(e, dict)]
    if raw_elems:
        _t0_roles = frozenset({"textfield", "textarea", "searchfield", "combobox", "axtextfield", "axtextarea", "axsearchfield", "axcombobox"})
        _t1_roles = frozenset({"button", "menubutton", "popupbutton", "checkbox", "radiobutton", "tab", "slider", "link", "menuitem"})

        def _fmt_elem(e: dict) -> str:
            s = f"[{e['id']}] {'[AppChrome] ' if web_page and not e.get('web') else ''}{e['role']} {json.dumps(e.get('name', ''), ensure_ascii=False)}"
            if e.get("state"):
                s += f" ({e['state']})"
            if e.get("value"):
                s += f" value={json.dumps(e['value'], ensure_ascii=False)}"
            if not e.get("off"):
                try:
                    rx = (float(e["x"]) - ox) / kx
                    ry = (float(e["y"]) - oy) / ky
                    if math.isfinite(rx) and math.isfinite(ry):
                        s += f" @{round(rx)},{round(ry)}"
                except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                    pass
            return s

        def _elem_tier(e: dict) -> int:
            rl = str(e.get("role") or "").strip().lower()
            nm = str(e.get("name") or "").strip()
            off_pen = 3 if e.get("off") else 0
            if rl in _t0_roles:
                return 0 + off_pen
            if rl in _t1_roles and nm and not nm.startswith("\u2039"):
                return 1 + off_pen
            return 2 + off_pen

        formatted = [_fmt_elem(e) for e in raw_elems]
        total_len = sum(len(s) for s in formatted)
        if total_len <= limit_chars:
            chosen_idxs = list(range(len(raw_elems)))
        else:
            # Select priority tiers first (editable inputs -> named interactive controls -> remaining)
            # so dense lists/chats NEVER starve composers, inputs, or search buttons out of `limit_chars`!
            order = sorted(range(len(raw_elems)), key=lambda i: (_elem_tier(raw_elems[i]), i))
            chosen_set: set[int] = set()
            used = 0
            for i in order:
                slen = len(formatted[i])
                if used + slen > limit_chars and chosen_set:
                    if _elem_tier(raw_elems[i]) == 0 and used + slen <= limit_chars + 1200:
                        pass
                    else:
                        continue
                chosen_set.add(i)
                used += slen
            chosen_idxs = sorted(chosen_set)
        below = False
        for i in chosen_idxs:
            e = raw_elems[i]
            if e.get("off") and not below:
                below = True
                lines.append("-- Offscreen elements below (operating by id auto-scrolls to them) --")
            lines.append(formatted[i])
        omitted = len(raw_elems) - len(chosen_idxs)
        if omitted > 0:
            lines.append(f"... ({omitted} lower-priority elements omitted; all visible inputs and key controls retained)")
    if not obs.get("elements"):
        lines.append("(No accessibility elements read; use screenshot pixel coordinates)" if shot else "(No accessibility elements read; call look to inspect screenshot)")
    return "\n".join(lines)


def fmt_obs_diff(
    obs: dict,
    prev_obs: dict | None,
    shot: dict | None,
    limit_chars: int = 3600,
    *,
    scaled: bool = False,
) -> str:
    """Compact LumaDive/Onsight-style AX delta for KV-cached turns on the same window.

    Emits only `+` added, `~` changed, and `-` removed elements (or `.` when unchanged)
    whenever the delta is materially shorter than the full element list; falls back to
    `fmt_obs(..., compact_header=True)` on app/window switches or large layout changes.
    """
    full = fmt_obs(obs, shot, limit_chars=limit_chars, scaled=scaled, compact_header=True)
    if not isinstance(prev_obs, dict):
        return full
    if (
        str(obs.get("app") or "") != str(prev_obs.get("app") or "")
        or str(obs.get("window") or "") != str(prev_obs.get("window") or "")
        or int(obs.get("pid") or 0) != int(prev_obs.get("pid") or 0)
    ):
        return full
    prev_full = fmt_obs(prev_obs, shot, limit_chars=limit_chars, scaled=scaled, compact_header=True)
    cur_lines = full.splitlines()
    prev_lines = prev_full.splitlines()

    def _parse_elem_lines(ls: list[str]) -> tuple[list[str], dict[str, str], list[str]]:
        hdr: list[str] = []
        by_id: dict[str, str] = {}
        order: list[str] = []
        in_elems = False
        for ln in ls:
            if not in_elems:
                hdr.append(ln)
                if ln.startswith("Elements ("):
                    in_elems = True
                continue
            if ln.startswith("["):
                rb = ln.find("]")
                if rb > 1:
                    eid_s = ln[1:rb]
                    by_id[eid_s] = ln
                    order.append(eid_s)
        return hdr, by_id, order

    cur_hdr, cur_map, cur_order = _parse_elem_lines(cur_lines)
    _, prev_map, prev_order = _parse_elem_lines(prev_lines)
    if not cur_map or not prev_map:
        return full

    changes: list[str] = []
    for eid_s in cur_order:
        line = cur_map[eid_s]
        old_line = prev_map.get(eid_s)
        if old_line is None:
            changes.append("+" + line)
        elif old_line != line:
            changes.append("~" + line)
    removed = [eid_s for eid_s in prev_order if eid_s not in cur_map]
    if removed:
        changes.append("-" + ",".join(removed[:40]) + ("..." if len(removed) > 40 else ""))

    if not changes:
        body = [". (AX elements unchanged; all prior [id]s remain valid)"]
    else:
        body = ["AX delta (+added, ~changed, -removed; unlisted [id]s unchanged):"] + changes
    diff_out = "\n".join(cur_hdr[:-1] + body)
    if len(diff_out) < int(len(full) * 0.72):
        return diff_out
    return full


def describe(a: dict, obs: dict) -> str:
    names = {e["id"]: e.get("name", "") for e in obs.get("elements", [])}
    op = a.get("op")
    if op == "open":
        return f"Open {a.get('app')}"
    if op == "url":
        return f"Open URL {str(a.get('url') or '')[:48]}"
    if op == "find_files":
        q = str(a.get("query") or "").strip()
        ext = str(a.get("ext") or "").strip()
        tag = " ".join(x for x in (q, f"*.{ext}" if ext else "") if x) or "recent"
        return f"Find files ({tag[:32]})"
    if op == "open_path":
        p = str(a.get("path") or "").strip()
        name = p.rsplit("/", 1)[-1] or p
        return ("Reveal " if a.get("reveal") else "Open ") + name[:36]
    if op == "set_value":
        v = str(a.get("value") or a.get("text") or "")
        return f"Set value '{v[:24]}{'...' if len(v) > 24 else ''}'"
    if op == "clipboard":
        sub = str(a.get("action") or a.get("mode") or "read").lower()
        if sub == "copy_file":
            name = str(a.get("path") or "").rsplit("/", 1)[-1]
            return f"Copy file {name[:32]}"
        return f"Clipboard {sub}"
    if op == "list_windows":
        return "List windows"
    if op == "focus_window":
        return f"Focus {str(a.get('app') or a.get('title') or 'window')[:32]}"
    if op == "read_app":
        return f"Read app {str(a.get('app') or 'front')[:28]}"
    if op == "read_file":
        name = str(a.get("path") or "").rsplit("/", 1)[-1]
        return f"Read file {name[:32]}"
    if op == "write_file":
        name = str(a.get("path") or "").rsplit("/", 1)[-1]
        return f"Write file {name[:32]}"
    if op == "browser":
        return f"Browser {str(a.get('action') or 'snapshot')[:20]}"
    if op in ("press", "right", "click", "double"):
        verb = {"right": "Right-click", "double": "Double-click"}.get(op, "Click")
        return f"{verb} {a.get('name_hint') or names.get(a.get('id')) or a.get('id') or 'screen point'}"
    if op == "type":
        raw_t = a.get("text", "")
        t = raw_t if isinstance(raw_t, str) else ("" if raw_t is None else repr(raw_t))
        return f"Type '{t[:24]}{'...' if len(t) > 24 else ''}'" + (" + Enter" if a.get("enter") else "")
    if op == "key":
        raw_t = a.get("times", 1)
        t_suffix = f" x{raw_t}" if (isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t > 1) else ""
        return f"Key {a.get('combo')}{t_suffix}"
    if op == "select":
        return f"Select {names.get(a.get('id')) or 'text'}"
    if op == "mark":
        return f"Highlight {names.get(a.get('id'), a.get('text') or 'location')}"
    if op == "hover":
        return f"Hover {names.get(a.get('id')) or a.get('name_hint') or ''}"
    if op == "drag":
        return "Drag"
    if op == "scroll":
        raw_dy = a.get("dy")
        if type(raw_dy) is int:
            return f"Scroll {'up' if raw_dy > 0 else 'down'} {abs(raw_dy)}"
        return f"Scroll {raw_dy!r}"
    if op == "release":
        return "Release"
    if op == "capture_window":
        return f"Capture {a.get('app') or 'front'} window"
    if op == "capture_screen":
        return "Capture screen"
    if op == "close_window":
        return "Close front window"
    if op == "paste_image":
        return "Paste graphic"
    return op or "?"


async def intent(
    llm: LLM,
    text: str,
    running: str | None,
    past: str,
    log,
    *,
    partial: str = "",
    awaiting_answer: bool = False,
) -> str:
    """Semantically classify speech as 'command' | 'stop' | 'chat' using SemanticGate (zero regex)."""
    gate = SemanticGate.from_llm(llm)
    try:
        verdict = await gate.classify_turn(
            text,
            active_task=running or "",
            recent_tasks=past or "",
            partial_hint=partial,
            awaiting_answer=awaiting_answer,
        )
        return verdict.legacy_kind
    except Exception as exc:  # noqa: BLE001
        log(f"intent check failed ({exc}); treating as a command")
        return "command"


class Agent:
    def __init__(self, cfg: dict, hands: Hands, log=print, lexicon=None):
        self.cfg = cfg
        self.hands = hands
        self.planner = LLM(cfg["planner"])
        self.vision = LLM(cfg["vision"])
        self.gate_engine = SemanticGate.from_llm(self.planner)
        self.history: list[dict] = []
        self.log = log
        self.lexicon = lexicon
        self.gate = asyncio.Event()
        self.gate.set()
        self.in_flight_act = asyncio.Event()
        self.in_flight_act.set()
        self.on_acted = None

    async def intent(self, text: str, running: str | None, *, partial: str = "", awaiting_answer: bool = False) -> str:
        verdict = await self.gate_engine.classify_turn(
            text,
            active_task=running or "",
            recent_tasks=self._history_text(),
            partial_hint=partial,
            awaiting_answer=awaiting_answer,
        )
        return verdict.legacy_kind

    def _history_text(self) -> str:
        if not self.history:
            return "(none)"
        out = []
        for h in self.history[-4:]:
            out.append(f"- User: {h['task']} -> Actions: {' ; '.join(h['steps'][-8:]) or 'none'} -> Result: {h['result']}")
        return "\n".join(out)

    async def run(self, task: str, *, on_acted=None) -> str:
        rec = {"task": task, "steps": [], "result": "running", "t": time.time()}
        acted_cb = on_acted if on_acted is not None else self.on_acted
        prior = self._history_text()
        self.history.append(rec)
        self.history = self.history[-8:]
        turns: list[dict] = []
        want_look = False
        t_start = time.perf_counter()
        try:
            health = await self.hands.call("/health")
            missing = [n for k, n in (("ax", "Accessibility"), ("screen", "Screen Recording")) if not health.get(k)]
            if not health.get("ax"):
                msg = "Glide lacks permissions: " + ", ".join(missing) + ". Enable them in System Settings -> Privacy & Security, then reopen Glide."
                rec["result"] = msg
                await self.hands.status("error", msg, [])
                return msg
            looks = 0
            last_type_target: dict | None = None
            unverified_paste_by_pid: dict[int, dict] = {}
            unverified_paste_by_app: dict[str, dict] = {}
            verified_target_by_pid: dict[int, dict] = {}
            verified_target_by_app: dict[str, dict] = {}
            held_keys_active: set[str] = set()
            last_error = ""
            unresolved_failure = ""
            unresolved_failures: set = set()
            edit_ledger = FieldEditLedger()
            focus_slot: tuple = ("init", 0)
            focus_gen = 0
            last_focused_field: tuple[tuple[int, str], int, str] | None = None
            _BOOL_KEYS: dict[str, tuple[str, ...]] = {
                "type": ("enter", "replace", "keys"),
                "click": ("double", "right", "quick"),
                "double": ("quick",),
                "right": ("quick",),
                "hover": ("quick",),
                "drag": ("check", "hold"),
            }
            for step in range(self.cfg["max_steps"]):
                await self.hands.status("thinking", task, rec["steps"])
                t0 = time.perf_counter()
                with_shot = want_look or self.cfg.get("screenshot", "always") == "always"
                obs = await self.hands.observe(screenshot=with_shot)
                t_obs = (time.perf_counter() - t0) * 1000
                if self.lexicon:
                    self.lexicon.see(obs)
                shot = obs.get("screenshot") if with_shot else None
                if with_shot and not shot:
                    if want_look:
                        raise RuntimeError("Screen capture failed (check Screen Recording permission): " + str(obs.get("screenshot_error", ""))[:80])
                    self.log(f"screenshot failed, element list only: {str(obs.get('screenshot_error', ''))[:120]}")
                user = [
                    f"Task: {task}",
                    f"Recent tasks:\n{prior}",
                    "Completed steps in this task: " + (" ; ".join(rec["steps"]) if rec["steps"] else "(none)"),
                    fmt_obs(obs, shot),
                ]
                if turns:
                    user.append("Last step feedback: " + turns[-1]["feedback"])
                content: list | str = "\n\n".join(user)
                llm = self.vision if want_look else self.planner
                if shot:
                    content = [
                        {"type": "text", "text": content + f"\n\nAttached screenshot ({shot['width']}x{shot['height']} px). Use screenshot pixels for click x,y."},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}},
                    ]
                reply = await llm.json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}])
                self.log(
                    f"step {step + 1}: observe {t_obs:.0f} ms ({len(obs.get('elements', []))} el, AX {obs.get('read_ms')} ms), "
                    f"{llm.spec['model']} {llm.last_ms:.0f} ms -> {json.dumps(reply, ensure_ascii=False)[:400]}"
                )
                want_look = False
                feedback = []
                step_failed = False
                target_pid = int((obs or {}).get("pid") or 0)
                for a in reply.get("actions") or []:
                    op = a.get("op")
                    if op == "wait":
                        await asyncio.sleep(min(3000, int(a.get("ms", 300))) / 1000)
                        continue
                    if op == "look":
                        looks += 1
                        if looks > 3:
                            raise RuntimeError("Repeated visual looks without actionable progress")
                        want_look = True
                        continue
                    act_op = dict(a)
                    for bk in _BOOL_KEYS.get(str(op or ""), ()):
                        if bk in act_op and not isinstance(act_op[bk], bool):
                            act_op[bk] = _strict_bool(act_op[bk], False)
                    if op == "click" and act_op.get("double"):
                        act_op["op"] = "double"
                        op = "double"

                    def _finite_coord_a(v: object) -> float | None:
                        if type(v) not in (int, float):
                            return None
                        try:
                            fv = float(v)
                        except (ValueError, TypeError, OverflowError):
                            return None
                        if not math.isfinite(fv):
                            return None
                        return 0.0 if fv == 0.0 else fv

                    if "expect_pid" in act_op:
                        ep_val_a, ep_err_a = parse_strict_int(
                            act_op.get("expect_pid"), field="expect_pid", min_val=0, max_val=2147483647
                        )
                        if ep_err_a or ep_val_a is None:
                            err_ep = ep_err_a or "invalid expect_pid"
                            rec["steps"].append(f"{act_op.get('op')} (failed: {err_ep})")
                            feedback.append(f"{act_op.get('op')} failed: {err_ep}")
                            step_failed = True
                            last_error = err_ep
                            unresolved_failure = err_ep
                            unresolved_failures.add(("op", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), str(act_op.get("op") or ""), f"invalid_expect_pid:{act_op.get('expect_pid')!r}"))
                            break
                        act_op["expect_pid"] = ep_val_a

                    if act_op.get("op") in ("click", "double", "right", "hover", "scroll", "type") and ("x" in act_op or "y" in act_op):
                        raw_ax, raw_ay = act_op.get("x"), act_op.get("y")
                        fx_a = _finite_coord_a(raw_ax)
                        fy_a = _finite_coord_a(raw_ay)
                        if fx_a is None or fy_a is None:
                            err_xy = f"invalid or missing coordinate x={raw_ax!r}, y={raw_ay!r}"
                            rec["steps"].append(f"{act_op.get('op')} (failed: {err_xy})")
                            feedback.append(f"{act_op.get('op')} failed: {err_xy}")
                            step_failed = True
                            last_error = err_xy
                            unresolved_failure = err_xy
                            unresolved_failures.add(("op", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), str(act_op.get("op") or ""), "invalid_xy"))
                            if act_op.get("op") == "type" and (bool(act_op.get("enter")) or "\n" in str(act_op.get("text") or "") or "\r" in str(act_op.get("text") or "")):
                                unresolved_failures.add(("submit", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), 1, None, str((obs or {}).get("window") or ""), None, ""))
                            break
                        if shot:
                            k = shot.get("pt_per_px")
                            fk = _finite_coord_a(k)
                            ox_a = _finite_coord_a(shot.get("origin_x") if shot.get("origin_x") is not None else 0.0)
                            oy_a = _finite_coord_a(shot.get("origin_y") if shot.get("origin_y") is not None else 0.0)
                            if fk is None or fk <= 0.0 or ox_a is None or oy_a is None:
                                err_xy = f"invalid screenshot pt_per_px: {k!r}"
                                rec["steps"].append(f"{act_op.get('op')} (failed: {err_xy})")
                                feedback.append(f"{act_op.get('op')} failed: {err_xy}")
                                step_failed = True
                                last_error = err_xy
                                unresolved_failure = err_xy
                                unresolved_failures.add(("op", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), str(act_op.get("op") or ""), "bad_geom"))
                                break
                            nx_a = ox_a + fx_a * fk
                            ny_a = oy_a + fy_a * fk
                            if not (math.isfinite(nx_a) and math.isfinite(ny_a)):
                                err_xy = f"scaled coordinate overflow x={raw_ax!r}, y={raw_ay!r}"
                                rec["steps"].append(f"{act_op.get('op')} (failed: {err_xy})")
                                feedback.append(f"{act_op.get('op')} failed: {err_xy}")
                                step_failed = True
                                last_error = err_xy
                                unresolved_failure = err_xy
                                unresolved_failures.add(("op", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), str(act_op.get("op") or ""), "invalid_xy"))
                                break
                            act_op["x"] = 0.0 if nx_a == 0.0 else nx_a
                            act_op["y"] = 0.0 if ny_a == 0.0 else ny_a
                        else:
                            act_op["x"] = fx_a
                            act_op["y"] = fy_a
                    if act_op.get("op") == "drag" and "path" in act_op:
                        raw_drag_path = act_op.get("path")
                        norm_drag_p: list[list[float]] = []
                        bad_drag_err = ""
                        if not isinstance(raw_drag_path, list) or not raw_drag_path:
                            bad_drag_err = f"invalid drag path: {raw_drag_path!r}"
                        else:
                            fk_d: float | None = 1.0
                            ox_d: float | None = 0.0
                            oy_d: float | None = 0.0
                            if shot:
                                fk_d = _finite_coord_a(shot.get("pt_per_px"))
                                ox_d = _finite_coord_a(shot.get("origin_x") if shot.get("origin_x") is not None else 0.0)
                                oy_d = _finite_coord_a(shot.get("origin_y") if shot.get("origin_y") is not None else 0.0)
                                if fk_d is None or fk_d <= 0.0 or ox_d is None or oy_d is None:
                                    bad_drag_err = f"invalid screenshot pt_per_px: {shot.get('pt_per_px')!r}"
                            if not bad_drag_err:
                                assert fk_d is not None and ox_d is not None and oy_d is not None
                                for dpt in raw_drag_path:
                                    if not isinstance(dpt, (list, tuple)) or len(dpt) != 2:
                                        bad_drag_err = f"invalid drag point: {dpt!r}"
                                        break
                                    dx0 = _finite_coord_a(dpt[0])
                                    dy0 = _finite_coord_a(dpt[1])
                                    if dx0 is None or dy0 is None:
                                        bad_drag_err = f"invalid drag coordinate: {dpt!r}"
                                        break
                                    if shot:
                                        sx0 = ox_d + dx0 * fk_d
                                        sy0 = oy_d + dy0 * fk_d
                                        if not (math.isfinite(sx0) and math.isfinite(sy0)):
                                            bad_drag_err = f"scaled drag coordinate overflow: {dpt!r}"
                                            break
                                        dx0 = 0.0 if sx0 == 0.0 else sx0
                                        dy0 = 0.0 if sy0 == 0.0 else sy0
                                    norm_drag_p.append([dx0, dy0])
                        if bad_drag_err:
                            rec["steps"].append(f"drag (failed: {bad_drag_err})")
                            feedback.append(f"drag failed: {bad_drag_err}")
                            step_failed = True
                            last_error = bad_drag_err
                            unresolved_failure = bad_drag_err
                            unresolved_failures.add(("op", int((obs or {}).get("pid") or 0), str((obs or {}).get("app") or "").strip().lower(), "drag", "invalid_xy"))
                            break
                        act_op["path"] = norm_drag_p
                    if act_op.get("op") in ("type", "click", "double") and "id" not in act_op and act_op.get("x") is not None and act_op.get("y") is not None and isinstance(obs, dict):
                        px, py = float(act_op["x"]), float(act_op["y"])
                        best_eid, best_dist, best_role = None, 1e9, ""
                        for el in obs.get("elements") or ():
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
                                if dist < best_dist:
                                    best_dist, best_eid, best_role = dist, el_id, str(el.get("role") or "")
                        if best_eid is not None:
                            if act_op.get("op") == "type":
                                act_op["id"] = best_eid
                                act_op.pop("x", None)
                                act_op.pop("y", None)
                            elif best_role in ("TextField", "TextArea", "ComboBox", "SearchField", "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"):
                                act_op["expect_target_id"] = best_eid
                                if obs.get("obs_gen") is not None:
                                    act_op["expect_obs_gen"] = obs["obs_gen"]
                                if target_pid and not act_op.get("expect_pid"):
                                    act_op["expect_pid"] = target_pid
                    while not self.gate.is_set():
                        await self.gate.wait()
                    label = describe(act_op, obs)
                    await self.hands.status("acting", reply.get("plan") or task, rec["steps"] + [label])
                    # Re-check pause gate after status await so PTT/speech starting mid-status blocks actuation!
                    while not self.gate.is_set():
                        await self.gate.wait()
                    if (act_op.get("op") in ("type", "set_value", "key", "paste_image") or (act_op.get("op") == "hold" and act_op.get("keys"))) and target_pid and not act_op.get("expect_pid"):
                        act_op["expect_pid"] = target_pid
                    obs_gen = (obs or {}).get("obs_gen")
                    if act_op.get("id") is not None and isinstance(obs_gen, int) and "expect_obs_gen" not in act_op:
                        act_op["expect_obs_gen"] = obs_gen
                    type_enter = bool(act_op.get("enter"))
                    type_replace = bool(act_op.get("replace"))
                    type_text = str(act_op.get("text") or "")
                    is_bare_enter_type = (
                        act_op.get("op") == "type"
                        and type_enter
                        and (not type_text)
                        and (not type_replace)
                    )
                    is_refocus_enter_type = is_bare_enter_type and (act_op.get("id") is not None)
                    is_submit = (
                        act_op.get("op") == "key" and is_submit_combo(str(act_op.get("combo") or ""))
                    ) or is_bare_enter_type
                    focus_slot, focus_gen = obs_focus_slot(obs, focus_slot, focus_gen)
                    sub_scope = (
                        int(act_op.get("expect_pid") or (obs or {}).get("pid") or 0),
                        str((obs or {}).get("app") or "").strip().lower(),
                    )
                    # Resolve active per-PID / PID-0 / unbound paste lock or verified target without
                    # allowing another positive-PID instance of the same app to clear PID A's lock!
                    active_pid_a, active_app_a = sub_scope
                    resolved_paste_a = resolve_scoped_target(active_pid_a, active_app_a, unverified_paste_by_pid, unverified_paste_by_app)
                    resolved_vt_a = resolve_scoped_target(active_pid_a, active_app_a, verified_target_by_pid, verified_target_by_app)
                    if resolved_paste_a is not None:
                        last_type_target = resolved_paste_a
                    elif resolved_vt_a is not None:
                        last_type_target = resolved_vt_a
                    elif not (
                        isinstance(last_type_target, dict)
                        and int(last_type_target.get("pid") or 0) == active_pid_a
                        and (active_pid_a > 0 or not active_app_a or str(last_type_target.get("app") or "").strip().lower() == active_app_a)
                    ):
                        last_type_target = None

                    def _op_sig_a(a_op: dict) -> str:
                        k_op = str(a_op.get("op") or "")
                        win_s = json.dumps(str((obs or {}).get("window") or ""), ensure_ascii=False)

                        def _nz(v: object) -> object:
                            fv_c = _finite_coord_a(v)
                            if fv_c is None:
                                return repr(v)
                            fv = round(fv_c, 1)
                            return 0.0 if fv == 0.0 else fv

                        def _el_meta(eid_v: object, *, include_val: bool = False) -> str:
                            if not isinstance(eid_v, int) or isinstance(eid_v, bool):
                                return ""
                            for el_i in (obs or {}).get("elements") or ():
                                if isinstance(el_i, dict) and el_i.get("id") == eid_v:
                                    val_part = ""
                                    if include_val and not el_i.get("secure") and el_i.get("value") is not None:
                                        vh = hashlib.sha256(str(el_i.get("value")).encode("utf-8", errors="replace")).hexdigest()[:16]
                                        val_part = f"|vh:{vh}"
                                    return f"|r:{str(el_i.get('role') or '').strip().lower()}|n:{json.dumps(str(el_i.get('name') or ''), ensure_ascii=False)}{val_part}"
                            return ""

                        if k_op in ("click", "double", "right", "hover", "press", "select"):
                            inc_v = k_op == "select"
                            if "id" in a_op:
                                to_part = f":to:{a_op.get('to_id')!r}{_el_meta(a_op.get('to_id'), include_val=inc_v)}" if "to_id" in a_op else ""
                                return f"id:{a_op.get('id')!r}|w:{win_s}{_el_meta(a_op.get('id'), include_val=inc_v)}{to_part}"
                            if a_op.get("x") is not None and a_op.get("y") is not None:
                                return f"xy:{_nz(a_op['x'])},{_nz(a_op['y'])}|w:{win_s}"
                            return f"w:{win_s}"
                        if k_op == "drag":
                            raw_p = a_op.get("path")
                            if isinstance(raw_p, list):
                                norm_p = [
                                    [_nz(pt[0]), _nz(pt[1])]
                                    if (isinstance(pt, (list, tuple)) and len(pt) >= 2 and _finite_coord_a(pt[0]) is not None and _finite_coord_a(pt[1]) is not None)
                                    else pt
                                    for pt in raw_p
                                ]
                            else:
                                norm_p = raw_p
                            return f"path:{norm_p!r}:h{int(bool(a_op.get('hold')))}|w:{win_s}"
                        if k_op == "hold":
                            return "+".join(sorted(str(k).strip().lower() for k in (a_op.get("keys") or []) if str(k).strip()))
                        if k_op == "scroll":
                            dy_v = a_op.get("dy")
                            if "id" in a_op:
                                return f"id:{a_op.get('id')!r}|w:{win_s}{_el_meta(a_op.get('id'))}:dy:{dy_v}"
                            if a_op.get("x") is not None and a_op.get("y") is not None:
                                return f"xy:{_nz(a_op['x'])},{_nz(a_op['y'])}|w:{win_s}:dy:{dy_v}"
                            return f"w:{win_s}:dy:{dy_v}"
                        if k_op == "open":
                            return str(a_op.get("app") or "").strip().lower()
                        if k_op == "url":
                            return str(a_op.get("url") or "").strip()
                        if k_op == "open_path":
                            return f"{str(a_op.get('path') or '').strip()}:app:{str(a_op.get('app') or '').strip().lower()}:rev{int(_strict_bool(a_op.get('reveal'), False))}"
                        if k_op == "clipboard":
                            c_act = str(a_op.get("action") or a_op.get("mode") or "read").strip().lower()
                            c_pay = str(a_op.get("path") or "") if c_act in ("copy_file", "file") else str(a_op.get("text") or "")
                            return f"{c_act}:{hashlib.sha256(c_pay.encode('utf-8', errors='replace')).hexdigest()[:24]}"
                        if k_op in ("read_file", "write_file"):
                            wf_h = (
                                hashlib.sha256(str(a_op.get("content") or "").encode("utf-8", errors="replace")).hexdigest()[:16]
                                if k_op == "write_file"
                                else ""
                            )
                            return f"{str(a_op.get('path') or '').strip()}:{wf_h}"
                        if k_op == "focus_window":
                            return f"{str(a_op.get('app') or '').strip().lower()}:{json.dumps(str(a_op.get('title') or ''), ensure_ascii=False)}"
                        if k_op == "capture_window":
                            return str(a_op.get("app") or "").strip().lower()
                        if k_op == "shell":
                            return hashlib.sha256(f"{a_op.get('cwd') or ''}|{a_op.get('cmd') or ''}".encode("utf-8", errors="replace")).hexdigest()[:24]
                        if k_op == "paste_image":
                            return hashlib.sha256(str(a_op.get("svg") or a_op.get("image") or "").encode("utf-8", errors="replace")).hexdigest()[:24]
                        if k_op in ("type", "set_value"):
                            if "id" in a_op:
                                return f"id:{a_op.get('id')!r}|w:{win_s}{_el_meta(a_op.get('id'))}"
                            return f"fid:{sub_fid_a!r}|w:{win_s}{_el_meta(sub_fid_a)}"
                        return str(a_op.get("id") if "id" in a_op else a_op.get("app") or "")

                    sub_win_a = str((obs or {}).get("window") or "")
                    foc_el_a = next(
                        (
                            el_f
                            for el_f in (obs or {}).get("elements") or ()
                            if isinstance(el_f, dict)
                            and (
                                el_f.get("focused") is True
                                or "focused" in str(el_f.get("state") or "").lower().replace(",", " ").split()
                            )
                        ),
                        None,
                    )
                    foc_fid_a = (
                        foc_el_a.get("id")
                        if isinstance(foc_el_a, dict) and isinstance(foc_el_a.get("id"), int) and not isinstance(foc_el_a.get("id"), bool)
                        else None
                    )
                    ftok = None
                    clicked_fid_a = (
                        last_focused_field[1]
                        if (
                            last_focused_field is not None
                            and last_focused_field[0] == sub_scope
                            and isinstance(last_focused_field[1], int)
                        )
                        else None
                    )
                    sub_fid_a = (
                        act_op.get("id")
                        if isinstance(act_op.get("id"), int) and not isinstance(act_op.get("id"), bool)
                        else (
                            last_type_target.get("id")
                            if isinstance(last_type_target, dict) and isinstance(last_type_target.get("id"), int) and not isinstance(last_type_target.get("id"), bool)
                            else (foc_fid_a if foc_fid_a is not None else clicked_fid_a)
                        )
                    )
                    sub_ftok_a = (
                        last_type_target.get("field_token")
                        if isinstance(last_type_target, dict) and isinstance(last_type_target.get("field_token"), int)
                        else None
                    )
                    sub_el_meta_a = ""
                    if isinstance(sub_fid_a, int) and not isinstance(sub_fid_a, bool):
                        for _el_sa in (obs or {}).get("elements") or ():
                            if isinstance(_el_sa, dict) and _el_sa.get("id") == sub_fid_a:
                                sub_el_meta_a = f"{str(_el_sa.get('role') or '').strip().lower()}|{str(_el_sa.get('name') or '')}"
                                break
                    if not sub_el_meta_a and isinstance(last_type_target, dict) and last_type_target.get("el_meta"):
                        sub_el_meta_a = str(last_type_target["el_meta"])
                    if (
                        not sub_el_meta_a
                        and last_focused_field is not None
                        and last_focused_field[0] == sub_scope
                        and last_focused_field[1] == sub_fid_a
                        and last_focused_field[2]
                    ):
                        sub_el_meta_a = last_focused_field[2]

                    if "id" in act_op:
                        parsed_aid, aid_err = parse_element_id(act_op.get("id"))
                        if aid_err or parsed_aid is None:
                            err_msg = aid_err or "invalid element id"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            # ALWAYS record a non-submit op keyed on the invalid ID so bare Return on another
                            # focused field (e.g. field 77) can NEVER discharge an invalid-ID empty-text submit!
                            unresolved_failures.add(("op", sub_scope[0], sub_scope[1], str(act_op.get("op") or ""), f"invalid_id:{act_op.get('id')!r}"))
                            if is_submit or (act_op.get("op") == "type" and (type_enter or "\n" in type_text or "\r" in type_text)):
                                unresolved_failures.add(("submit", *sub_scope, 1, None, sub_win_a, None, ""))
                            break
                        act_op["id"] = parsed_aid
                        sub_fid_a = parsed_aid
                        sub_el_meta_a = ""
                        for _el_sa2 in (obs or {}).get("elements") or ():
                            if isinstance(_el_sa2, dict) and _el_sa2.get("id") == sub_fid_a:
                                sub_el_meta_a = f"{str(_el_sa2.get('role') or '').strip().lower()}|{str(_el_sa2.get('name') or '')}"
                                break
                    if "to_id" in act_op:
                        parsed_tid, tid_err = parse_element_id(act_op.get("to_id"), field="to_id")
                        if tid_err or parsed_tid is None:
                            err_msg = tid_err or "invalid element to_id"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add(("op", sub_scope[0], sub_scope[1], str(act_op.get("op") or ""), f"invalid_to_id:{act_op.get('to_id')!r}"))
                            break
                        act_op["to_id"] = parsed_tid
                    if act_op.get("op") == "scroll":
                        dy_val_a, dy_err_a = parse_strict_int(act_op.get("dy"), field="dy", min_val=-300, max_val=300)
                        if dy_err_a or dy_val_a is None:
                            err_msg = "missing required integer 'dy' field" if "dy" not in act_op else (dy_err_a or "invalid scroll dy")
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            dy_hint_a = canonical_int_hint(act_op.get("dy"), min_val=-300, max_val=300)
                            sig_sc_a = _op_sig_a({**act_op, "dy": dy_hint_a}) if dy_hint_a is not None else _op_sig_a(act_op)
                            unresolved_failures.add(("op", sub_scope[0], sub_scope[1], "scroll", sig_sc_a))
                            break
                        act_op["dy"] = dy_val_a
                    if act_op.get("op") == "type" and ("text" not in act_op or not isinstance(act_op.get("text"), str)):
                        err_msg = "missing or non-string required 'text' field"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("op", sub_scope[0], sub_scope[1], "type", f"missing_text:{_op_sig_a(act_op)}"))
                        if type_enter:
                            unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, sub_ftok_a, sub_el_meta_a))
                        break
                    if act_op.get("op") == "type" and text_triggers_quit_with_held(type_text, held_keys_active):
                        err_msg = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("op", sub_scope[0], sub_scope[1], "type", _op_sig_a(act_op)))
                        break
                    if act_op.get("op") == "hold" and is_quit_hold(act_op.get("keys") or [], held_keys_active):
                        err_msg = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("op", sub_scope[0], sub_scope[1], "hold", _op_sig_a(act_op)))
                        break
                    if (is_submit or (act_op.get("op") == "type" and (type_enter or "\n" in type_text or "\r" in type_text))) and has_ambiguous_scope_guard(
                        active_pid_a,
                        active_app_a,
                        unverified_paste_by_pid,
                        unverified_paste_by_app,
                        verified_target_by_pid,
                        verified_target_by_app,
                    ):
                        err_msg = "refused: cannot verify frontmost application before guarded submission"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, sub_ftok_a, sub_el_meta_a))
                        break
                    if (
                        act_op.get("op") == "type"
                        and text_triggers_paste_with_held(type_text, held_keys_active)
                        and (type_enter or "\n" in type_text or "\r" in type_text)
                    ):
                        err_msg = "cannot verify clipboard paste triggered while modifier is held before Enter"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        break

                    if act_op.get("op") == "key":
                        raw_kc_a = str(act_op.get("combo") or "")
                        if has_disallowed_key_whitespace(raw_kc_a):
                            err_msg = f"invalid key combo: {raw_kc_a!r}"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            if looks_like_submit_combo(raw_kc_a):
                                unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            else:
                                unresolved_failures.add(("key", sub_scope[0], sub_scope[1], raw_kc_a.strip().lower(), 1))
                            break
                        if is_quit_combo(raw_kc_a.strip(" \t")) or key_triggers_quit_with_held(raw_kc_a.strip(" \t"), held_keys_active):
                            err_msg = "refused: cmd+q is blocked; use cmd+w to close window/tab"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add(("key", sub_scope[0], sub_scope[1], raw_kc_a.strip().lower(), 1))
                            break
                        kt_val, kt_err = parse_positive_int(
                            act_op.get("times"),
                            present=("times" in act_op),
                            default=1,
                            min_val=1,
                            max_val=100,
                            field="times",
                        )
                        if kt_err or kt_val is None:
                            err_msg = kt_err or "invalid key times"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            if looks_like_submit_combo(str(act_op.get("combo") or "")):
                                unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            else:
                                unresolved_failures.add(("key", sub_scope[0], sub_scope[1], str(act_op.get("combo") or "").strip().lower(), 1))
                            break
                        act_key_times = kt_val
                    else:
                        act_key_times = 1

                    def _discard_agent_submit(
                        scope_now: tuple[int, str],
                        *,
                        times: int = 1,
                        field_id: int | None = None,
                        window: str = "",
                        field_token: int | None = None,
                        el_meta: str = "",
                    ) -> None:
                        spid, sapp = scope_now
                        for item in list(unresolved_failures):
                            if not (isinstance(item, tuple) and len(item) >= 3 and item[0] == "submit"):
                                continue
                            opid, oapp = int(item[1] or 0), str(item[2] or "").strip().lower()
                            oreq = int(item[3]) if len(item) >= 4 else 1
                            ofid = item[4] if len(item) >= 5 else None
                            owin = str(item[5] or "") if len(item) >= 6 else ""
                            oftok = item[6] if len(item) >= 7 else None
                            oel_meta = str(item[7] or "") if len(item) >= 8 else ""
                            if times < oreq:
                                continue
                            if ofid is not None and (field_id != ofid or (owin and window and owin != window)):
                                continue
                            if oftok is not None and field_token != oftok:
                                continue
                            if oel_meta and oel_meta != el_meta:
                                continue
                            if (
                                (spid > 0 and opid == spid and (not oapp or not sapp or oapp == sapp))
                                or (spid == 0 and opid == 0 and oapp == sapp)
                            ):
                                unresolved_failures.discard(item)

                    if is_submit:
                        sub_slot = obs_slot_id(obs, act_op["id"]) if act_op.get("id") is not None else focus_slot
                        if edit_ledger.has_unresolved_for_slot(sub_slot):
                            err_msg = "target field does not yet match all required edits in order"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add(("submit", *sub_scope, act_key_times, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            break
                        act_op.update(edit_ledger.native_submit_guards(slot=sub_slot, is_inline=False))
                    if is_submit and isinstance(last_type_target, dict):
                        blocked_submit = (
                            last_type_target.get("unverified")
                            or (last_type_target.get("focus_lost") and not is_refocus_enter_type)
                        )
                        if blocked_submit:
                            err_msg = str(
                                last_type_target.get("reason")
                                or (
                                    "entered text did not verify in target field; re-enter or verify before pressing Enter"
                                    if last_type_target.get("unverified") and not last_type_target.get("focus_lost")
                                    else "keyboard focus left target field after typing; verify focus before pressing Enter"
                                )
                            )
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add(("submit", *sub_scope, act_key_times, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            break
                        if not is_refocus_enter_type:
                            if last_type_target.get("id") is not None:
                                act_op["expect_focus_id"] = last_type_target["id"]
                            act_op["expect_focused_type"] = True
                        if (
                            isinstance(last_type_target.get("value"), str)
                            and not last_type_target.get("secure")
                            and (not is_refocus_enter_type or last_type_target.get("id") in (None, act_op.get("id")))
                        ):
                            act_op["expect_focus_value"] = last_type_target["value"]
                            if last_type_target.get("truncated"):
                                act_op["expect_focus_truncated"] = True
                    # Any `type` containing `\n` or `\r` over an active unverified paste lock MUST be
                    # rejected even when `enter=False`, because keystroke backends emit Return for `\n`!
                    if (
                        act_op.get("op") == "type"
                        and ("\n" in type_text or "\r" in type_text)
                        and isinstance(last_type_target, dict)
                        and last_type_target.get("unverified")
                        and (
                            last_type_target.get("id") is None
                            or act_op.get("id") is None
                            or last_type_target.get("id") == act_op.get("id")
                        )
                    ):
                        err_msg = "cannot verify text containing newline while clipboard paste is unverified; replace without newline or verify first"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        break
                    # Inline append + Enter (`replace=False, enter=True`) must NOT submit over an
                    # existing unverified paste/type lock on the same or unscoped field!
                    if (
                        act_op.get("op") == "type"
                        and type_enter
                        and (not type_replace)
                        and type_text
                        and isinstance(last_type_target, dict)
                        and last_type_target.get("unverified")
                        and (
                            last_type_target.get("id") is None
                            or act_op.get("id") is None
                            or last_type_target.get("id") == act_op.get("id")
                        )
                    ):
                        err_msg = str(
                            last_type_target.get("reason")
                            or "prior paste on this field is unverified; replace or verify full content before pressing Enter"
                        )
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        break
                    obs_editable_ids = editable_element_ids(obs)
                    obs_editable_vals = editable_element_values(obs)
                    if act_op.get("op") == "type" and type_enter and (type_replace or type_text):
                        pre_slot = obs_slot_id(obs, act_op["id"]) if act_op.get("id") is not None else focus_slot
                        if type_replace and (edit_ledger.has_unresolved() or edit_ledger.has_completed_obligations()):
                            act_op["read_before"] = True
                        inline_blocked, exp_comp, exp_pend = edit_ledger.inline_submit_precheck(
                            pre_slot,
                            text=type_text,
                            replace=type_replace,
                            task_text=task,
                            editable_ids=obs_editable_ids,
                        )
                        if inline_blocked:
                            if not type_replace and type_text:
                                edit_ledger.record_failure(
                                    pre_slot,
                                    type_text,
                                    False,
                                    obs_before_vals=obs_editable_vals,
                                    task_text=task,
                                    editable_ids=obs_editable_ids,
                                )
                            err_msg = "target field does not yet match all required edits in order"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            break
                        if exp_comp is not None:
                            act_op["expect_composed_value"] = exp_comp
                        if exp_pend is not None:
                            act_op["expect_pending_appends"] = exp_pend
                        act_op.update(
                            edit_ledger.native_submit_guards(
                                slot=pre_slot,
                                text=type_text,
                                replace=type_replace,
                                is_inline=True,
                                task_text=task,
                            )
                        )
                    elif (
                        act_op.get("op") == "type"
                        and (type_replace or type_text)
                        and not type_enter
                        and (edit_ledger.has_unresolved() or edit_ledger.has_completed_obligations())
                    ):
                        pre_slot = obs_slot_id(obs, act_op["id"]) if act_op.get("id") is not None else focus_slot
                        if type_replace:
                            act_op["read_before"] = True
                        _, _, exp_pend = edit_ledger.inline_submit_precheck(
                            pre_slot,
                            text=type_text,
                            replace=type_replace,
                            task_text=task,
                            editable_ids=obs_editable_ids,
                        )
                        if exp_pend is not None:
                            act_op["expect_pending_appends"] = exp_pend
                        guards_draft = edit_ledger.native_submit_guards(
                            slot=pre_slot,
                            text=type_text,
                            replace=type_replace,
                            is_inline=True,
                            task_text=task,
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
                    is_noop_type = (
                        act_op.get("op") == "type"
                        and (not type_text)
                        and (not type_replace)
                        and (not type_enter)
                    )
                    may_commit = (
                        act_op.get("op") not in ("hover", "mark", "capture_window", "scroll", "release")
                        and not is_noop_type
                        and not (act_op.get("op") == "key" and not str(act_op.get("combo") or "").strip())
                        and not (act_op.get("op") == "hold" and not (act_op.get("keys") or []))
                    )
                    if act_op.get("op") == "set_value" and ("value" not in act_op or act_op.get("value") is None) and ("text" not in act_op or act_op.get("text") is None):
                        err_msg = "missing required 'value' field"
                        last_type_target = {"id": act_op.get("id"), "unverified": True, "reason": err_msg}
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        unresolved_failures.add("other")
                        break
                    split_replace_enter_a = (
                        act_op.get("op") == "type"
                        and type_enter
                        and type_replace
                        and isinstance(last_type_target, dict)
                        and bool(last_type_target.get("unverified"))
                    )
                    if may_commit:
                        self.in_flight_act.clear()
                    try:
                        if split_replace_enter_a:
                            r_rep = await self.hands.act({**act_op, "enter": False})
                            if not r_rep.get("ok") or r_rep.get("verified") is not True:
                                err_unv_rep = str(r_rep.get("error") or "replacement text was not verified before Enter; blocked submission")
                                r = {**r_rep, "ok": False, "error": err_unv_rep}
                            else:
                                while not self.gate.is_set():
                                    await self.gate.wait()
                                ret_op_a: dict = {"op": "key", "combo": "return", "expect_focused_type": True}
                                if act_op.get("expect_pid"):
                                    ret_op_a["expect_pid"] = act_op["expect_pid"]
                                if act_op.get("id") is not None:
                                    ret_op_a["expect_focus_id"] = act_op["id"]
                                if isinstance(r_rep.get("value"), str) and not r_rep.get("secure"):
                                    ret_op_a["expect_focus_value"] = r_rep["value"]
                                    if r_rep.get("truncated"):
                                        ret_op_a["expect_focus_truncated"] = True
                                r_ret_a = await self.hands.act(ret_op_a)
                                if not r_ret_a.get("ok"):
                                    r = {**r_rep, "ok": False, "error": str(r_ret_a.get("error") or "guarded Enter failed after replacement")}
                                else:
                                    r = r_rep
                        else:
                            r = await self.hands.act(act_op)
                        paste_unverified_now = bool(
                            act_op.get("op") == "type"
                            and r.get("ok")
                            and not type_enter
                            and (type_replace or type_text)
                            and not r.get("verified")
                        )
                        committed_now = bool(
                            may_commit
                            and ((r.get("ok") and not paste_unverified_now) or (type(r.get("executed")) is int and r.get("executed") > 0))
                        )
                        if committed_now and acted_cb is not None:
                            acted_cb()
                    except BaseException:
                        # An in-flight substantive native request that was cancelled or lost its HTTP
                        # receipt may have already executed natively: mark its slot non-replayable
                        # so a same-slot wording revision cannot duplicate it.
                        if may_commit and acted_cb is not None:
                            acted_cb()
                        raise
                    finally:
                        if may_commit:
                            self.in_flight_act.set()
                    paste_readable_mismatch = bool(
                        act_op.get("op") == "type"
                        and r.get("ok")
                        and not type_enter
                        and (type_replace or type_text)
                        and r.get("value") is not None
                        and not r.get("verified")
                    )
                    paste_unverified = paste_unverified_now
                    if act_op.get("op") == "type":
                        if r.get("ok") and act_op.get("id") is not None:
                            focus_slot = obs_slot_id(obs, act_op["id"])
                        if is_noop_type:
                            pass
                        elif is_bare_enter_type:
                            if r.get("ok"):
                                last_type_target = None
                                clear_scoped_target(sub_scope[0], sub_scope[1], unverified_paste_by_pid, unverified_paste_by_app)
                                clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                        elif r.get("ok") and not type_enter:
                            held_paste_t = text_triggers_paste_with_held(type_text, held_keys_active)
                            if held_paste_t:
                                paste_lock_at = record_scoped_target(
                                    sub_scope[0],
                                    sub_scope[1],
                                    {
                                        "id": act_op.get("id"),
                                        "unverified": True,
                                        "reason": "cannot verify clipboard paste triggered while modifier is held before Enter",
                                    },
                                    unverified_paste_by_pid,
                                    unverified_paste_by_app,
                                )
                                clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                                last_type_target = paste_lock_at
                            else:
                                prev_unv = (
                                    isinstance(last_type_target, dict)
                                    and bool(last_type_target.get("unverified"))
                                    and (not type_replace)
                                    and (
                                        last_type_target.get("id") is None
                                        or act_op.get("id") is None
                                        or last_type_target.get("id") == act_op.get("id")
                                    )
                                )
                                eff_unv = paste_unverified or prev_unv
                                last_type_target = {
                                    "id": act_op.get("id"),
                                    "pid": sub_scope[0],
                                    "app": sub_scope[1],
                                    "field_token": r.get("field_token") if isinstance(r.get("field_token"), int) else None,
                                    "el_meta": sub_el_meta_a,
                                    "focus_lost": (r.get("focused") is False),
                                    "unverified": eff_unv,
                                    "value": None if eff_unv else (r.get("value") if isinstance(r.get("value"), str) else None),
                                    "truncated": bool(r.get("truncated")),
                                    "secure": bool(r.get("secure")),
                                    **(
                                        {"reason": str(last_type_target.get("reason") or "prior paste on this field is unverified; verify full content before Enter")}
                                        if (prev_unv and not paste_unverified)
                                        else (
                                            {"reason": "cannot verify entered text before Enter (field value unreadable)"}
                                            if (paste_unverified and r.get("value") is None)
                                            else {}
                                        )
                                    ),
                                }
                                if not eff_unv and type_replace:
                                    clear_scoped_target(sub_scope[0], sub_scope[1], unverified_paste_by_pid, unverified_paste_by_app)
                                if not eff_unv and isinstance(last_type_target.get("value"), str):
                                    record_scoped_target(sub_scope[0], sub_scope[1], last_type_target, verified_target_by_pid, verified_target_by_app)
                        elif not r.get("ok"):
                            err_s = str(r.get("error") or "typing did not complete safely; refocus before pressing Enter")
                            err_low_a = err_s.lower()
                            focus_only_fail = (
                                "keyboard focus left" in err_low_a
                                and isinstance(r.get("value"), str)
                            )
                            pre_mutation_reject = (
                                not r.get("pasted")
                                and not r.get("uncertain_execution")
                                and not isinstance(r.get("value"), str)
                                and err_low_a.startswith((
                                    "refused:", "stale:", "keyboard focus left",
                                    "keyboard focus did not land", "no element", "aborted",
                                ))
                            )
                            prev_unv_a = isinstance(last_type_target, dict) and bool(last_type_target.get("unverified"))
                            last_type_target = {
                                "id": act_op.get("id"),
                                "pid": sub_scope[0],
                                "app": sub_scope[1],
                                "field_token": r.get("field_token") if isinstance(r.get("field_token"), int) else sub_ftok_a,
                                "el_meta": sub_el_meta_a,
                                "focus_lost": True,
                                "unverified": (prev_unv_a if pre_mutation_reject else (not focus_only_fail)),
                                "value": r.get("value") if focus_only_fail else None,
                                "truncated": bool(r.get("truncated")) if focus_only_fail else False,
                                "secure": bool(r.get("secure")),
                                "reason": err_s,
                            }
                            if r.get("uncertain_execution") or r.get("pasted"):
                                record_scoped_target(sub_scope[0], sub_scope[1], last_type_target, unverified_paste_by_pid, unverified_paste_by_app)
                                clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                        else:
                            last_type_target = None
                            clear_scoped_target(sub_scope[0], sub_scope[1], unverified_paste_by_pid, unverified_paste_by_app)
                            clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                    elif act_op.get("op") == "hold":
                        if r.get("ok") or r.get("uncertain_execution"):
                            prev_h_a = set(held_keys_active)
                            new_h_a = [str(k).strip().lower() for k in (act_op.get("keys") or []) if str(k).strip()]
                            if r.get("ok"):
                                held_keys_active = set(new_h_a)
                            else:
                                held_keys_active = prev_h_a | set(new_h_a)
                            if is_paste_hold(new_h_a, prev_h_a):
                                paste_lock_ah = record_scoped_target(
                                    sub_scope[0],
                                    sub_scope[1],
                                    {
                                        "id": None,
                                        "unverified": True,
                                        "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                                    },
                                    unverified_paste_by_pid,
                                    unverified_paste_by_app,
                                )
                                clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                                last_type_target = paste_lock_ah
                    elif act_op.get("op") == "key":
                        # Only a SUCCEEDING submit key clears the pending type guard; navigation keys
                        # (e.g. Left arrow) and rejected submits never unlock a lost-focus guard.
                        # Direct clipboard paste shortcuts (`cmd+v`, `command+v`, `ctrl+v`) OR held-modifier + `v` mark paste unverified!
                        if is_submit and r.get("ok"):
                            last_type_target = None
                            clear_scoped_target(sub_scope[0], sub_scope[1], unverified_paste_by_pid, unverified_paste_by_app)
                            clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                        elif (r.get("ok") or (type(r.get("executed")) is int and r.get("executed") > 0) or bool(r.get("uncertain_execution"))) and is_paste_with_held(str(act_op.get("combo") or ""), held_keys_active):
                            paste_lock_a = record_scoped_target(
                                sub_scope[0],
                                sub_scope[1],
                                {
                                    "id": None,
                                    "unverified": True,
                                    "reason": "cannot verify clipboard paste before Enter; inspect screen before submitting",
                                },
                                unverified_paste_by_pid,
                                unverified_paste_by_app,
                            )
                            clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                            last_type_target = paste_lock_a
                        if r.get("ok"):
                            kparts = [p.strip().lower() for p in str(act_op.get("combo") or "").split("+") if p.strip()]
                            if any(p in ("tab", "escape", "esc", "f6") for p in kparts):
                                focus_gen += 1
                                focus_slot, focus_gen = obs_focus_slot(obs, ("moved", focus_gen), focus_gen)
                                last_focused_field = None
                    elif r.get("ok") and act_op.get("op") not in ("hover", "mark", "capture_window", "scroll", "release", "hold", "list_windows", "read_app", "find_files", "read_file", "clipboard", "paste_image"):
                        if act_op.get("op") in ("click", "double", "right", "press", "select"):
                            if act_op.get("id") is not None:
                                focus_slot = obs_slot_id(obs, act_op["id"])
                                last_focused_field = (sub_scope, int(act_op["id"]), sub_el_meta_a)
                            elif act_op.get("expect_target_id") is not None and type(act_op.get("expect_target_id")) is int:
                                tgt_tid = int(act_op["expect_target_id"])
                                tgt_meta = ""
                                for _el_t in (obs or {}).get("elements") or ():
                                    if isinstance(_el_t, dict) and _el_t.get("id") == tgt_tid:
                                        tgt_meta = f"{str(_el_t.get('role') or '').strip().lower()}|{str(_el_t.get('name') or '')}"
                                        break
                                focus_slot = obs_slot_id(obs, tgt_tid)
                                last_focused_field = (sub_scope, tgt_tid, tgt_meta)
                            elif act_op.get("x") is not None and act_op.get("y") is not None:
                                focus_slot = obs_slot_xy(obs, act_op["x"], act_op["y"])
                                last_focused_field = None
                            else:
                                focus_gen += 1
                                focus_slot = ("moved", focus_gen)
                                last_focused_field = None
                        # Refocus clicks restore focus (`focus_lost=False`), rebind a confirmed ID
                        # when initial typing had no ID, preserve verified expected content, and
                        # never clear an unverified paste lock.
                        if act_op.get("op") in ("click", "double", "right", "press", "select") and isinstance(last_type_target, dict):
                            if last_type_target.get("unverified"):
                                pass
                            elif isinstance(last_type_target.get("value"), str) and (
                                act_op.get("id") is None
                                or last_type_target.get("id") is None
                                or act_op.get("id") == last_type_target.get("id")
                            ):
                                rebound_id = act_op.get("id") if (last_type_target.get("id") is None and act_op.get("id") is not None) else last_type_target.get("id")
                                last_type_target = record_scoped_target(
                                    sub_scope[0],
                                    sub_scope[1],
                                    {**last_type_target, "id": rebound_id, "focus_lost": False},
                                    verified_target_by_pid,
                                    verified_target_by_app,
                                )
                            else:
                                last_type_target = None
                                clear_scoped_target(sub_scope[0], sub_scope[1], verified_target_by_pid, verified_target_by_app)
                        elif act_op.get("op") in ("open", "url", "open_path", "focus_window"):
                            last_focused_field = None
                            new_pid_a = int(r.get("pid") or 0)
                            if isinstance(last_type_target, dict):
                                old_pid_a = int(last_type_target.get("pid") or 0)
                                old_app_a = str(last_type_target.get("app") or "").strip().lower()
                                if last_type_target.get("unverified"):
                                    record_scoped_target(old_pid_a, old_app_a, last_type_target, unverified_paste_by_pid, unverified_paste_by_app)
                                elif isinstance(last_type_target.get("value"), str):
                                    record_scoped_target(old_pid_a, old_app_a, last_type_target, verified_target_by_pid, verified_target_by_app)
                            if new_pid_a > 0:
                                if new_pid_a in unverified_paste_by_pid:
                                    last_type_target = unverified_paste_by_pid[new_pid_a]
                                elif new_pid_a in verified_target_by_pid:
                                    last_type_target = verified_target_by_pid[new_pid_a]
                                elif isinstance(last_type_target, dict) and int(last_type_target.get("pid") or 0) == new_pid_a:
                                    pass
                                else:
                                    last_type_target = None
                            elif isinstance(last_type_target, dict) and last_type_target.get("unverified") and int(last_type_target.get("pid") or 0) == 0:
                                pass
                            else:
                                last_type_target = None
                        else:
                            last_type_target = None
                    ftok = r.get("field_token") if isinstance(r.get("field_token"), int) else None
                    cur_slot_k = obs_slot_id(obs, act_op["id"]) if act_op.get("id") is not None else focus_slot
                    cur_type_tgt = ("tok", ftok) if ftok is not None else cur_slot_k
                    if ftok is not None:
                        edit_ledger.bind_slot(cur_slot_k, cur_type_tgt)
                    if act_op.get("op") == "type" and (
                        r.get("focused") is False
                        or (not r.get("ok") and "keyboard focus left" in str(r.get("error") or "").lower())
                    ):
                        focus_gen += 1
                        focus_slot = ("moved", focus_gen)
                    def _obs_before_for(eid: Any) -> str | None:
                        if eid is None or not isinstance(obs, dict):
                            return None
                        for el in obs.get("elements") or ():
                            if el.get("id") == eid:
                                if el.get("secure") or el.get("subrole") == "AXSecureTextField":
                                    return None
                                val = el.get("value")
                                if isinstance(val, str) and len(val) < 400 and not (val and all(c in "*\u2022\u25cf\u2219" for c in val)):
                                    return val
                        return None

                    fail_bval = r["before"] if (not r.get("secure") and isinstance(r.get("before"), str)) else None
                    fail_btrunc = bool(r.get("before_truncated"))
                    fail_obs_val = _obs_before_for(act_op.get("id")) if not r.get("secure") else None
                    if paste_readable_mismatch:
                        err_msg = "text did not enter accurately into target field"
                        rec["steps"].append(f"{label} (failed: {err_msg})")
                        feedback.append(f"{label} failed: {err_msg}")
                        step_failed = True
                        last_error = err_msg
                        unresolved_failure = err_msg
                        edit_ledger.record_failure(
                            cur_type_tgt,
                            type_text,
                            type_replace,
                            slot=cur_slot_k,
                            before_val=fail_bval,
                            before_truncated=fail_btrunc,
                            obs_before_val=fail_obs_val,
                            obs_before_vals=obs_editable_vals,
                            may_have_mutated=True,
                            task_text=task,
                            editable_ids=obs_editable_ids,
                        )
                        break
                    rec["steps"].append(label + ("" if r.get("ok") else f" (failed: {r.get('error')})"))
                    if paste_unverified and r.get("ok"):
                        unver_msg = "cannot verify entered text (field value unreadable)"
                        feedback.append(f"{label} ok ({unver_msg})")
                        unresolved_failure = unver_msg
                        edit_ledger.record_failure(
                            cur_type_tgt,
                            type_text,
                            type_replace,
                            slot=cur_slot_k,
                            before_val=fail_bval,
                            before_truncated=fail_btrunc,
                            obs_before_val=fail_obs_val,
                            obs_before_vals=obs_editable_vals,
                            may_have_mutated=True,
                            task_text=task,
                            editable_ids=obs_editable_ids,
                        )
                    else:
                        feedback.append(label + (" ok" if r.get("ok") else f" failed: {r.get('error')}"))
                    if not r.get("ok") or (act_op.get("op") == "set_value" and not r.get("verified", False)):
                        step_failed = True
                        last_error = str(r.get("error") or "action failed")
                        unresolved_failure = last_error
                        if is_submit:
                            unresolved_failures.add(("submit", *sub_scope, act_key_times, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        elif act_op.get("op") == "key" and looks_like_submit_combo(str(act_op.get("combo") or "")):
                            unresolved_failures.add(("submit", *sub_scope, act_key_times, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        elif act_op.get("op") in ("type", "set_value"):
                            is_sv = act_op.get("op") == "set_value"
                            sv_val = str(act_op.get("value") if act_op.get("value") is not None else (act_op.get("text") or ""))
                            eff_txt = sv_val if is_sv else type_text
                            eff_rep = True if is_sv else type_replace
                            if is_sv:
                                last_type_target = {"id": act_op.get("id"), "pid": sub_scope[0], "unverified": True, "reason": last_error}
                            if (not is_sv) and type_enter and "keyboard focus left" in last_error.lower() and isinstance(r.get("value"), str):
                                unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                            else:
                                err_low = last_error.lower()
                                pre_blocked = err_low.startswith(("refused:", "stale:", "keyboard focus left", "no element", "aborted"))
                                guard_rej = "does not yet match all required edits" in err_low
                                edit_ledger.record_failure(
                                    cur_type_tgt,
                                    eff_txt,
                                    eff_rep,
                                    slot=cur_slot_k,
                                    before_val=fail_bval,
                                    before_truncated=fail_btrunc,
                                    obs_before_val=fail_obs_val,
                                    obs_before_vals=obs_editable_vals,
                                    may_have_mutated=(not pre_blocked),
                                    guard_rejected=guard_rej,
                                    task_text=task,
                                    editable_ids=obs_editable_ids,
                                )
                                if not is_sv and type_enter:
                                    unresolved_failures.add(("submit", *sub_scope, 1, sub_fid_a, sub_win_a, (ftok if "ftok" in locals() and ftok is not None else sub_ftok_a), sub_el_meta_a))
                        elif act_op.get("op") == "key":
                            unresolved_failures.add(("key", sub_scope[0], sub_scope[1], str(act_op.get("combo") or "").strip().lower(), act_key_times))
                        else:
                            unresolved_failures.add(("op", sub_scope[0], sub_scope[1], str(act_op.get("op") or ""), _op_sig_a(act_op)))
                        break
                    is_ro_clipboard = (
                        act_op.get("op") == "clipboard"
                        and str(act_op.get("action") or act_op.get("mode") or "read").strip().lower() in ("read", "get")
                    )
                    def _discard_agent_op(kind_d: str, sig_d: str = "", count_d: int = 1) -> None:
                        spid, sapp = sub_scope
                        for item in list(unresolved_failures):
                            if not isinstance(item, tuple) or len(item) < 5:
                                continue
                            if item[0] == "key" and kind_d == "key":
                                opid, oapp, ocombo, oreq = int(item[1] or 0), str(item[2] or ""), str(item[3] or ""), int(item[4] or 1)
                                if ocombo == sig_d and count_d >= oreq and ((spid > 0 and opid == spid) or (spid == 0 and opid == 0 and oapp == sapp)):
                                    unresolved_failures.discard(item)
                            elif item[0] == "op" and kind_d == "op":
                                opid, oapp, oop, osig = int(item[1] or 0), str(item[2] or ""), str(item[3] or ""), str(item[4] or "")
                                if oop == str(act_op.get("op") or "") and osig == sig_d and ((spid > 0 and opid == spid) or (spid == 0 and opid == 0 and oapp == sapp)):
                                    unresolved_failures.discard(item)

                    substantive = (
                        act_op.get("op") not in ("hover", "mark", "capture_window", "scroll", "release", "list_windows", "read_app", "find_files", "read_file")
                        and not is_ro_clipboard
                        and not is_noop_type
                        and not paste_unverified
                        and not (act_op.get("op") == "key" and not str(act_op.get("combo") or "").strip())
                        and not (act_op.get("op") == "hold" and not (act_op.get("keys") or []))
                    )
                    if not substantive and act_op.get("op") in ("scroll", "hover", "capture_window", "release", "hold"):
                        # Exact self-retry of a previously failed non-substantive op clears ONLY its own exact failure.
                        _discard_agent_op("op", _op_sig_a(act_op))
                        if not unresolved_failures and not edit_ledger.has_unresolved():
                            unresolved_failure = ""
                    if substantive:
                        if is_submit:
                            edit_ledger.clear_completed_for_slot(focus_slot)
                            eff_sub_ftok = ftok if ftok is not None else sub_ftok_a
                            _discard_agent_submit(
                                sub_scope,
                                times=act_key_times,
                                field_id=sub_fid_a,
                                window=sub_win_a,
                                field_token=eff_sub_ftok,
                                el_meta=sub_el_meta_a,
                            )
                            if act_op.get("op") == "type":
                                _discard_agent_op("op", f"missing_text:{_op_sig_a(act_op)}")
                        elif act_op.get("op") == "key":
                            _discard_agent_op("key", str(act_op.get("combo") or "").strip().lower(), act_key_times)
                        elif act_op.get("op") in ("type", "set_value"):
                            is_sv = act_op.get("op") == "set_value"
                            eff_txt = str(act_op.get("value") if act_op.get("value") is not None else (act_op.get("text") or "")) if is_sv else type_text
                            eff_rep = True if is_sv else type_replace
                            if is_sv:
                                last_type_target = {"id": act_op.get("id"), "value": r.get("value"), "verified": True}
                            if (eff_txt, eff_rep) != ("", False):
                                vval = (
                                    r["value"]
                                    if (r.get("verified") is True and isinstance(r.get("value"), str) and not r.get("truncated") and not r.get("secure"))
                                    else None
                                )
                                edit_ledger.record_success(
                                    cur_type_tgt,
                                    eff_txt,
                                    eff_rep,
                                    vval,
                                    slot=cur_slot_k,
                                    full_replace_verified=bool(r.get("verified") is True and eff_rep and not r.get("secure")),
                                    appended_end=bool(r.get("verified") is True and (not eff_rep) and r.get("appended_end") is True and not r.get("secure")),
                                    before_val=r["before"] if isinstance(r.get("before"), str) else None,
                                    before_truncated=bool(r.get("before_truncated")),
                                    before_unchanged=bool(r.get("before_unchanged")),
                                    before_sha256=r["before_sha256"] if (isinstance(r.get("before_sha256"), str) and not r.get("secure")) else None,
                                    value_sha256=r["value_sha256"] if (isinstance(r.get("value_sha256"), str) and not r.get("secure")) else None,
                                    pending_appends_satisfied=(r.get("pending_appends_satisfied") if isinstance(r.get("pending_appends_satisfied"), bool) else None),
                                    is_submit=bool(type_enter and not is_sv),
                                    task_text=task,
                                    editable_ids=obs_editable_ids,
                                )
                                if edit_ledger.has_unresolved(cur_type_tgt):
                                    unresolved_failure = "target field does not yet match all required edits in order"
                                    if isinstance(last_type_target, dict):
                                        last_type_target["unverified"] = True
                                        last_type_target["reason"] = unresolved_failure
                            if not is_sv and type_enter:
                                eff_sub_ftok_t = ftok if ftok is not None else sub_ftok_a
                                _discard_agent_submit(
                                    sub_scope,
                                    field_id=sub_fid_a,
                                    window=sub_win_a,
                                    field_token=eff_sub_ftok_t,
                                    el_meta=sub_el_meta_a,
                                )
                            _discard_agent_op("op", _op_sig_a(act_op))
                            _discard_agent_op("op", f"missing_text:{_op_sig_a(act_op)}")
                        elif act_op.get("op") == "paste_image":
                            _discard_agent_op("op", _op_sig_a(act_op))
                        else:
                            _discard_agent_op("op", _op_sig_a(act_op))
                        if not unresolved_failures and not edit_ledger.has_unresolved():
                            unresolved_failure = ""
                    await asyncio.sleep(0.08 if op in ("type", "key") else 0.15 if op != "open" else 0.35)
                turns.append({"feedback": "; ".join(feedback) or "(no action)"})
                reply_done = _strict_bool(reply.get("done"), False)
                if reply_done and not rec["steps"] and not (reply.get("say") or "").strip():
                    self.history.remove(rec)
                    self.log("not a command, ignored")
                    await self.hands.status("idle", "")
                    return ""
                if reply_done and not step_failed and not unresolved_failure:
                    say = reply.get("say") or "Done"
                    rec["result"] = say
                    secs = time.perf_counter() - t_start
                    self.log(f"done in {secs:.1f} s, {step + 1} step(s): {say}")
                    await self.hands.status("done", say, rec["steps"])
                    if self.cfg.get("speak"):
                        subprocess.Popen(["/usr/bin/say", "--", say])
                    return say
                if reply.get("done") and unresolved_failure:
                    turns[-1]["feedback"] = (
                        f"{turns[-1]['feedback']}; cannot claim completion while prior failure/refusal "
                        f"({unresolved_failure}) remains unresolved without a succeeding action"
                    )
            rec["result"] = unresolved_failure or last_error or "Step limit reached before completion"
            await self.hands.status("error", rec["result"], rec["steps"])
            return rec["result"]
        except asyncio.CancelledError:
            rec["result"] = "Interrupted by user"
            raise
        except Exception as exc:  # noqa: BLE001
            rec["result"] = f"Error: {exc}"[:200]
            self.log(f"error: {exc}")
            await self.hands.status("error", rec["result"], rec["steps"])
            return rec["result"]
        finally:
            self.in_flight_act.set()
