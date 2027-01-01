"""Core observation formatter, action narrator, semantic intent helper, and standalone agent loop.

All natural-language intent classification uses `SemanticGate` (zero regex rules).
Conversation history is carried structurally so follow-up revisions and corrections
resolve naturally against recent actions.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time

from .hands import Hands
from .llm import LLM
from .semantic_gate import SemanticGate, _strict_bool
from .text_utils import FieldEditLedger, editable_element_ids, editable_element_values, is_submit_combo

SYSTEM = """You are Glide, a fast and reliable computer-use assistant operating this desktop.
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


def fmt_obs(obs: dict, shot: dict | None = None, limit_chars: int = 9000, scaled: bool = False) -> str:
    """Format accessibility observation and window metadata on the screenshot coordinate scale."""
    k = shot["pt_per_px"] if shot else 1.0
    kx, ky = (k * shot["width"] / 1000, k * shot["height"] / 1000) if shot and scaled else (k, k)
    ox, oy = (shot["origin_x"], shot["origin_y"]) if shot else (0, 0)
    now = time.localtime()
    weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    lines = [
        f"Time: {time.strftime('%Y-%m-%d %H:%M', now)} ({weekdays[now.tm_wday]})",
        f"Front app: {obs.get('app')} ({obs.get('bundle')}) | Window: {obs.get('window') or '-'}",
        "Running apps: " + ", ".join(obs.get("apps", [])[:30]),
        "Elements (id role name [value] @center):",
    ]
    used = 0
    web_page = any(e.get("web") for e in obs.get("elements", []))
    if web_page:
        lines[-1] += "  [AppChrome] marks browser/app chrome controls; remaining items are inside page content."
    below = False
    for e in obs.get("elements", []):
        if e.get("off") and not below:
            below = True
            lines.append("-- Offscreen elements below (operating by id auto-scrolls to them) --")
        s = f"[{e['id']}] {'[AppChrome] ' if web_page and not e.get('web') else ''}{e['role']} {json.dumps(e.get('name', ''), ensure_ascii=False)}"
        if e.get("state"):
            s += f" ({e['state']})"
        if e.get("value"):
            s += f" value={json.dumps(e['value'], ensure_ascii=False)}"
        if not e.get("off"):
            s += f" @{round((e['x'] - ox) / kx)},{round((e['y'] - oy) / ky)}"
        used += len(s)
        if used > limit_chars:
            lines.append(f"... ({len(obs['elements']) - e['id'] + 1} more elements omitted)")
            break
        lines.append(s)
    if not obs.get("elements"):
        lines.append("(No accessibility elements read; use screenshot pixel coordinates)" if shot else "(No accessibility elements read; call look to inspect screenshot)")
    return "\n".join(lines)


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
    if op in ("press", "right", "click", "double"):
        verb = {"right": "Right-click", "double": "Double-click"}.get(op, "Click")
        return f"{verb} {a.get('name_hint') or names.get(a.get('id')) or a.get('id') or 'screen point'}"
    if op == "type":
        t = a.get("text", "")
        return f"Type '{t[:24]}{'...' if len(t) > 24 else ''}'" + (" + Enter" if a.get("enter") else "")
    if op == "key":
        return f"Key {a.get('combo')}" + (f" x{a['times']}" if a.get("times", 1) > 1 else "")
    if op == "select":
        return f"Select {names.get(a.get('id')) or 'text'}"
    if op == "mark":
        return f"Highlight {names.get(a.get('id'), a.get('text') or 'location')}"
    if op == "hover":
        return f"Hover {names.get(a.get('id')) or a.get('name_hint') or ''}"
    if op == "drag":
        return "Drag"
    if op == "scroll":
        return f"Scroll {'up' if (a.get('dy') or 0) > 0 else 'down'} {abs(int(a.get('dy') or 0))}"
    if op == "release":
        return "Release"
    if op == "capture_window":
        return f"Capture {a.get('app')} window"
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
            last_error = ""
            unresolved_failure = ""
            unresolved_failures: set = set()
            edit_ledger = FieldEditLedger()
            focus_slot: tuple = ("init", 0)
            focus_gen = 0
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
                    if act_op.get("op") in ("click", "double", "right", "type") and shot and "x" in act_op:
                        k = shot["pt_per_px"]
                        act_op["x"] = shot["origin_x"] + float(act_op["x"]) * k
                        act_op["y"] = shot["origin_y"] + float(act_op["y"]) * k
                    if act_op.get("op") in ("type", "click", "double") and act_op.get("id") is None and act_op.get("x") is not None and act_op.get("y") is not None and isinstance(obs, dict):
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
                    if act_op.get("op") in ("type", "key", "paste_image") and target_pid and not act_op.get("expect_pid"):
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
                    if is_submit:
                        sub_slot = ("id", act_op["id"]) if act_op.get("id") is not None else focus_slot
                        if edit_ledger.has_unresolved_for_slot(sub_slot):
                            err_msg = "target field does not yet match all required edits in order"
                            rec["steps"].append(f"{label} (failed: {err_msg})")
                            feedback.append(f"{label} failed: {err_msg}")
                            step_failed = True
                            last_error = err_msg
                            unresolved_failure = err_msg
                            unresolved_failures.add("submit")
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
                            unresolved_failures.add("submit")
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
                    obs_editable_ids = editable_element_ids(obs)
                    obs_editable_vals = editable_element_values(obs)
                    if act_op.get("op") == "type" and type_enter and (type_replace or type_text):
                        pre_slot = ("id", act_op["id"]) if act_op.get("id") is not None else focus_slot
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
                            unresolved_failures.add("submit")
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
                        pre_slot = ("id", act_op["id"]) if act_op.get("id") is not None else focus_slot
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
                    if may_commit:
                        self.in_flight_act.clear()
                    try:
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
                            and ((r.get("ok") and not paste_unverified_now) or int(r.get("executed") or 0) > 0)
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
                            focus_slot = ("id", act_op["id"])
                        if is_noop_type:
                            pass
                        elif is_bare_enter_type:
                            if r.get("ok"):
                                last_type_target = None
                        elif r.get("ok") and not type_enter:
                            last_type_target = {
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
                            err_s = str(r.get("error") or "typing did not complete safely; refocus before pressing Enter")
                            focus_only_fail = (
                                "keyboard focus left" in err_s.lower()
                                and isinstance(r.get("value"), str)
                            )
                            last_type_target = {
                                "id": act_op.get("id"),
                                "focus_lost": True,
                                "unverified": not focus_only_fail,
                                "value": r.get("value") if focus_only_fail else None,
                                "truncated": bool(r.get("truncated")) if focus_only_fail else False,
                                "secure": bool(r.get("secure")),
                                "reason": err_s,
                            }
                        else:
                            last_type_target = None
                    elif act_op.get("op") == "key":
                        # Only a SUCCEEDING submit key clears the pending type guard; navigation keys
                        # (e.g. Left arrow) and rejected submits never unlock a lost-focus guard.
                        if is_submit and r.get("ok"):
                            last_type_target = None
                        if r.get("ok"):
                            kparts = [p.strip().lower() for p in str(act_op.get("combo") or "").split("+") if p.strip()]
                            if any(p in ("tab", "escape", "esc", "f6") for p in kparts):
                                focus_gen += 1
                                focus_slot = ("moved", focus_gen)
                    elif r.get("ok") and act_op.get("op") not in ("hover", "mark", "capture_window", "scroll", "release", "hold"):
                        if act_op.get("op") in ("click", "double", "right", "press", "select"):
                            if act_op.get("id") is not None:
                                focus_slot = ("id", act_op["id"])
                            elif act_op.get("x") is not None and act_op.get("y") is not None:
                                focus_slot = ("xy", round(float(act_op["x"])), round(float(act_op["y"])))
                            else:
                                focus_gen += 1
                                focus_slot = ("moved", focus_gen)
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
                                last_type_target = {**last_type_target, "id": rebound_id, "focus_lost": False}
                            else:
                                last_type_target = None
                        else:
                            last_type_target = None
                    ftok = r.get("field_token") if isinstance(r.get("field_token"), int) else None
                    cur_slot_k = ("id", act_op["id"]) if act_op.get("id") is not None else focus_slot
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
                    if not r.get("ok"):
                        step_failed = True
                        last_error = str(r.get("error") or "action failed")
                        unresolved_failure = last_error
                        if is_submit:
                            unresolved_failures.add("submit")
                        elif act_op.get("op") == "type":
                            if type_enter and "keyboard focus left" in last_error.lower() and isinstance(r.get("value"), str):
                                unresolved_failures.add("submit")
                            else:
                                err_low = last_error.lower()
                                pre_blocked = err_low.startswith(("refused:", "stale:", "keyboard focus left", "no element", "aborted"))
                                guard_rej = "does not yet match all required edits" in err_low
                                edit_ledger.record_failure(
                                    cur_type_tgt,
                                    type_text,
                                    type_replace,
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
                                if type_enter:
                                    unresolved_failures.add("submit")
                        else:
                            unresolved_failures.add("other")
                        break
                    substantive = (
                        act_op.get("op") not in ("hover", "mark", "capture_window", "scroll", "release")
                        and not is_noop_type
                        and not paste_unverified
                        and not (act_op.get("op") == "key" and not str(act_op.get("combo") or "").strip())
                        and not (act_op.get("op") == "hold" and not (act_op.get("keys") or []))
                    )
                    if substantive:
                        if is_submit:
                            edit_ledger.clear_completed_for_slot(focus_slot)
                            unresolved_failures.discard("submit")
                            unresolved_failures.discard("other")
                        elif act_op.get("op") == "type":
                            if (type_text, type_replace) != ("", False):
                                vval = (
                                    r["value"]
                                    if (r.get("verified") is True and isinstance(r.get("value"), str) and not r.get("truncated") and not r.get("secure"))
                                    else None
                                )
                                edit_ledger.record_success(
                                    cur_type_tgt,
                                    type_text,
                                    type_replace,
                                    vval,
                                    slot=cur_slot_k,
                                    full_replace_verified=bool(r.get("verified") is True and type_replace and not r.get("secure")),
                                    appended_end=bool(r.get("verified") is True and (not type_replace) and r.get("appended_end") is True and not r.get("secure")),
                                    before_val=r["before"] if isinstance(r.get("before"), str) else None,
                                    before_truncated=bool(r.get("before_truncated")),
                                    before_unchanged=bool(r.get("before_unchanged")),
                                    before_sha256=r["before_sha256"] if (isinstance(r.get("before_sha256"), str) and not r.get("secure")) else None,
                                    value_sha256=r["value_sha256"] if (isinstance(r.get("value_sha256"), str) and not r.get("secure")) else None,
                                    pending_appends_satisfied=(r.get("pending_appends_satisfied") if isinstance(r.get("pending_appends_satisfied"), bool) else None),
                                    is_submit=bool(type_enter),
                                    task_text=task,
                                    editable_ids=obs_editable_ids,
                                )
                                if edit_ledger.has_unresolved(cur_type_tgt):
                                    unresolved_failure = "target field does not yet match all required edits in order"
                                    if isinstance(last_type_target, dict):
                                        last_type_target["unverified"] = True
                                        last_type_target["reason"] = unresolved_failure
                            if type_enter:
                                unresolved_failures.discard("submit")
                            unresolved_failures.discard("other")
                        elif act_op.get("op") == "paste_image":
                            for tgt_k in list(edit_ledger.pending) + list(edit_ledger.composed):
                                if tgt_k == cur_type_tgt or focus_slot == ("init", 0):
                                    edit_ledger.clear_target(tgt_k)
                            unresolved_failures.discard("other")
                        else:
                            unresolved_failures.discard("other")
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
