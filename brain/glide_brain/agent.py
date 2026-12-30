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
from .semantic_gate import SemanticGate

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

    async def run(self, task: str) -> str:
        rec = {"task": task, "steps": [], "result": "running", "t": time.time()}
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
                    if op == "click" and a.get("double"):
                        a = {**a, "op": "double"}
                    if a.get("op") in ("click", "double", "right") and shot and "x" in a:
                        k = shot["pt_per_px"]
                        a = {**a, "x": shot["origin_x"] + float(a["x"]) * k, "y": shot["origin_y"] + float(a["y"]) * k}
                    await self.gate.wait()
                    label = describe(a, obs)
                    await self.hands.status("acting", reply.get("plan") or task, rec["steps"] + [label])
                    r = await self.hands.act(a)
                    rec["steps"].append(label + ("" if r.get("ok") else f" (failed: {r.get('error')})"))
                    feedback.append(label + (" ok" if r.get("ok") else f" failed: {r.get('error')}"))
                    if not r.get("ok"):
                        break
                    await asyncio.sleep(0.08 if op in ("type", "key") else 0.15 if op != "open" else 0.35)
                turns.append({"feedback": "; ".join(feedback) or "(no action)"})
                if reply.get("done") and not rec["steps"] and not (reply.get("say") or "").strip():
                    self.history.remove(rec)
                    self.log("not a command, ignored")
                    await self.hands.status("idle", "")
                    return ""
                if reply.get("done"):
                    say = reply.get("say") or "Done"
                    rec["result"] = say
                    secs = time.perf_counter() - t_start
                    self.log(f"done in {secs:.1f} s, {step + 1} step(s): {say}")
                    await self.hands.status("done", say, rec["steps"])
                    if self.cfg.get("speak"):
                        subprocess.Popen(["/usr/bin/say", "--", say])
                    return say
            rec["result"] = "Step limit reached before completion"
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
