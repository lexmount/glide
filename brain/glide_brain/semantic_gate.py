"""Unified neural-semantic turn detection, interruption gate, and fast-path router.

Replaces all brittle regex-based language matching (`STOP_ONLY`, `FILLER`, `PURE_OPEN`,
`PURE_URL`, `OPEN_VERB`, `instant.py`, and regex-based `interruption.py` rules) with
a single fast, language-agnostic, structured-JSON semantic intelligence layer backed
by a sub-second non-reasoning LLM (`deepseek-v4.1-flash-1214` by default).

Design follows modern full-duplex voice agent architectures (LiveKit TurnDetector /
Pipecat interruption frames / decoupled fast-router + vision-planner):
1. `classify_turn(...)` -> 11-way full-duplex intent + addressee + semantic EOU (`complete`)
2. `check_eou(...)` -> semantic end-of-utterance pause detector (ignoring ASR punctuation)
3. `route_fast(...)` -> single-call semantic router for safe atomic OS actions and
   speculative app prefetching (generalizes across all languages, phrasings, and negations)
"""

from __future__ import annotations

import collections
import inspect
import json
import logging
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from .text_utils import bare_alnum, is_echo

log = logging.getLogger("glide_brain.semantic_gate")

DEFAULT_AGENT_NAMES = ("glide", "assistant", "agent", "skydive", "computer", "bot", "buddy")

VALID_INTENTS = frozenset({
    "STOP",
    "CORRECTION",
    "APPEND",
    "UNDO",
    "SWITCH",
    "INSERT",
    "QUESTION",
    "BACKCHANNEL",
    "SIDE_TALK",
    "BACKGROUND",
    "COMMAND",
    "UNCERTAIN",
})

# Structural OS-level safety allowlist for zero-vision atomic key chords (strictly non-destructive).
SAFE_ATOMIC_KEYS = frozenset({
    "escape", "esc", "tab", "shift+tab",
    "up", "down", "left", "right", "pageup", "pagedown", "home", "end", "f5",
    "ctrl+tab", "ctrl+shift+tab", "cmd+shift+[", "cmd+shift+]",
    "cmd+r", "ctrl+r",
    "cmd+=", "ctrl+=", "cmd+-", "ctrl+-",
    "cmd+t", "ctrl+t",
    "cmd+[", "cmd+]", "alt+left", "alt+right",
})


def _strict_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return default


@dataclass(frozen=True)
class TurnVerdict:
    """Structured semantic judgement of a heard user utterance."""

    intent: str
    addressed: bool
    complete: bool = True
    summary: str = ""
    replaces_old: str = ""
    uncertain: bool = False

    @property
    def legacy_kind(self) -> str:
        """3-way mapping ('stop' | 'chat' | 'command') for simple callers."""
        if self.uncertain:
            return "command"
        if self.intent == "STOP" and self.addressed:
            return "stop"
        if not self.addressed or self.intent in ("BACKCHANNEL", "SIDE_TALK", "BACKGROUND"):
            return "chat"
        return "command"

    @property
    def interruption_kind(self) -> str:
        """4-way selective interruption verdict ('stop' | 'redirect' | 'ignore' | 'command')."""
        if self.uncertain:
            return "stop"
        if not self.addressed or self.intent in ("BACKCHANNEL", "SIDE_TALK", "BACKGROUND"):
            return "ignore"
        if self.intent == "STOP":
            return "stop"
        if self.intent in ("CORRECTION", "APPEND", "UNDO", "SWITCH", "INSERT"):
            return "redirect"
        return "command"


@dataclass(frozen=True)
class FastRoute:
    """Result of `SemanticGate.route_fast`: atomic OS op, direct text answer, or planner (+prefetch)."""

    mode: str  # "instant" | "answer" | "plan"
    op: dict[str, Any] | None = None
    label: str = ""
    prefetch_app: str = ""
    answer: str = ""


@dataclass(frozen=True)
class TurnRoute:
    """Combined single-call turn classification + fast route (eliminates serial 2-call voice latency)."""

    verdict: TurnVerdict
    route: FastRoute


_TURN_GATE_SYSTEM = """You are the real-time full-duplex semantic turn & interruption gate for a computer-use agent.
Classify ONE newly transcribed speech utterance in any language and return ONLY a compact JSON object:
{
  "intent": "STOP" | "CORRECTION" | "APPEND" | "UNDO" | "SWITCH" | "INSERT" | "QUESTION" | "BACKCHANNEL" | "SIDE_TALK" | "BACKGROUND" | "COMMAND",
  "addressed": true | false,
  "complete": true | false,
  "summary": "short 1-line summary",
  "replaces_old": "for CORRECTION or SWITCH, what old part is superseded, else empty string"
}

Intent definitions:
- STOP: User directly tells the assistant to halt, pause, abort, or cancel the ongoing task or next remaining step.
  CRITICAL EXCEPTIONS (NEVER classify as STOP):
  1. Negated stops (e.g. telling the assistant not to stop and to continue) -> BACKCHANNEL (addressed: true).
  2. Reported or quoted speech (quoting someone else or reading text aloud) -> SIDE_TALK/BACKGROUND (addressed: false).
  3. Noun or place uses (e.g. a transit stop or place name) -> SIDE_TALK/BACKGROUND (addressed: false), or QUESTION if asking the assistant about it.
  4. Speech addressed to a different human whose name does NOT match the assistant's persona/names -> SIDE_TALK (addressed: false).
  5. Actionable commands targeting an external domain object or OS UI element (such as closing a browser/window/tab/app, cancelling a calendar event, cancelling a store order, stopping media playback, OR recalling/unsending/withdrawing a just-sent chat message or file) -> SWITCH (when abandoning the prior task for a new OS action like closing a browser/window), UNDO (if reverting a just-completed action mid-task), or COMMAND (addressed: true), NEVER STOP! Interpret polysemous words in ANY language using the active task context: if the user tells the assistant to halt/abort its own run with no replacement action, that is STOP; if the user says to close a browser/window/tab, open another app/site, or "never mind, open X instead", that is SWITCH or COMMAND, NEVER bare STOP!
- CORRECTION: User revises a parameter, wording, or target location/app while keeping the same underlying ongoing goal (must relate to the active task, target app, or visible screen).
- APPEND: User adds an extra requirement explicitly extending the SAME active goal without abandoning it.
- UNDO: User asks to revert, undo, recall, or unsend a specific action or message (addressed: true).
- SWITCH: User abandons the ongoing goal to start a distinct, self-contained computer task (such as launching or switching to another application, closing a browser/window/tab, opening a different site, or giving a new self-contained command like taking a screenshot and sending it to someone while a different task was running). Set `replaces_old` to the superseded goal. Never classify an explicit app-open, window-close, or new computer task as BACKCHANNEL, APPEND, or bare STOP.
- INSERT: User asks to handle an urgent subtask or question first and then return to the original task.
- QUESTION: User asks a factual, screen-content, or progress question.
- BACKCHANNEL: Brief passive acknowledgement, nod, filler, or gratitude ("mm-hmm", "ok", "thanks") that does not request or urge a specific action (in any language).
  CRITICAL: Urging or prompting the assistant to perform a concrete action right now (e.g., telling it to send, submit, click, open, recall, or finish) is ALWAYS COMMAND (addressed: true), NEVER BACKCHANNEL! And if the assistant just asked the user a direct question (awaiting_answer=true), a brief confirmation/answer IS addressed COMMAND, not BACKCHANNEL.
- SIDE_TALK: Speech directed at another human, off-topic human logistics, or overheard multi-party office conversation discussing off-screen work or objects that have no connection to `Active task`, `Current page/app`, or `Last assistant reply` and do not address the assistant or issue a self-contained computer command -> addressed: false.
- BACKGROUND: Overheard ambient voice, media audio, or distant speaker (especially when acoustic rel_db <= -10.0 dB and unrelated to the active task, current app, or last assistant reply).
- COMMAND: Direct actionable instruction or request addressed to the assistant.

ASR & completeness guidance:
- If both a live partial transcript and final transcript are given, account for minor ASR homophone slips in the final pass when the partial and context make the intent clear.
- complete: judge semantic/grammatical completeness of the utterance, IGNORING any trailing punctuation that ASR inserts at pauses. Return false if the utterance clearly breaks off mid-clause expecting a required object, recipient, value, or continuation; return true if it is a complete thought or command.
- If acoustic rel_db <= -10.0 dB and the utterance is unrelated to the screen/conversation and not an unmistakable direct stop, strongly prefer BACKGROUND (addressed: false).
- If the utterance clearly references the active app/task, something just mentioned in `Last assistant reply`, or explicitly directs the computer to act or stop, NEVER dismiss it as SIDE_TALK, BACKGROUND, or BACKCHANNEL!"""


_EOU_SYSTEM = """You are a semantic end-of-utterance (EOU) detector for a real-time voice computer-use agent.
Given an in-progress ASR transcript right after a brief pause in speech, decide whether the user has finished their instruction or paused mid-sentence expecting to say more.
Return ONLY a compact JSON object: {"complete": true | false}

Rules:
- ASR systems frequently append terminal punctuation at mid-sentence pauses — IGNORE trailing punctuation and judge pure grammatical and semantic completeness.
- Return {"complete": false} when the utterance ends on a conjunction, preposition, filler/hesitation, dangling transitive verb missing its direct/indirect object or value (e.g., "...and cc", "...give it.", "...set it to", "...forward the attachment to", "...open", trailing comma/colon/ellipsis), or is an incomplete opening fragment.
- Return {"complete": true} when the utterance expresses a complete, self-contained request, question, or direct stop."""


_FAST_ROUTE_SYSTEM = """You are the ultra-fast semantic command router for Glide, a desktop computer-use assistant on macOS (screen vision, keyboard/mouse control, plus live microphone ASR/TTS whenever Voice input available is true).
Decide whether the user's request is:
1) Atomic instant execution (ONLY when the entire request is completely fulfilled by ONE safe OS action):
   {"mode": "instant", "op": <op_object>, "label": "<short human description>"}
   Allowed <op_object> shapes:
   - Open/switch to an installed app (must match one of installed_apps verbatim): {"op": "open", "app": "<exact name from installed_apps>"}
   - Open a specific website URL/domain directly: {"op": "url", "url": "<https://... or domain>"}
   - Scroll up or down: {"op": "scroll", "dy": <positive int up, negative int down, default +/-5>}
   - Safe non-destructive keyboard shortcut using these exact chords:
     next tab -> "ctrl+tab", previous tab -> "ctrl+shift+tab",
     new tab -> "<mod>+t",
     reload/refresh -> "<mod>+r",
     zoom in -> "<mod>+=", zoom out -> "<mod>+-",
     browser back/forward -> "cmd+[" / "cmd+]" (darwin) or "alt+left" / "alt+right" (linux/win),
     navigation/cancel -> "escape", "up", "down", "left", "right", "pageup", "pagedown", "home", "end":
     {"op": "key", "combo": "<exact chord>"}
2) Direct answer without looking at the screen (ONLY for:
   - pure general-knowledge/conceptual/advice questions needing NO screen inspection, OR
   - direct conversational greetings / microphone & hearing availability checks in any language asking whether the assistant is present or can hear the user — obey `Voice input available`: if true and Input mode is voice confirm warmly and briefly that you CAN hear them right now; if true and Input mode is typed confirm briefly that voice input is enabled; if false truthfully state that voice input is disabled/unconfigured in this session and invite typed commands!):
   {"mode": "answer", "answer": "<concise, direct answer in the user's language respecting any length constraint>"}
3) Full vision-action planner (ANY screen-dependent question like "what is this window title/status", multi-step task, negated command like "don't open X", dictation/writing, clicking UI elements, searching, closing windows/tabs, undo, quitting an app, sending/deleting, or ambiguous request):
   {"mode": "plan", "prefetch_app": "<exact name from installed_apps ONLY if the user positively asks to open/switch to that app as step 1 AND it is NOT already front_app, else empty string>"}

Strict rules:
- NEVER return mode="instant" for negated instructions, multi-clause tasks ("open X and do Y"), questions, website/online/search requests (NEVER map a website request to a similarly named local desktop app!), or destructive commands.
- NEVER return mode="answer" if the user asks about the current screen, current window, visible files, emails, or anything requiring looking at the desktop!
- For app names, always pick the EXACT matching name from installed_apps; if already equal to front_app, leave prefetch_app empty."""


_UNIFIED_TURN_ROUTE_SYSTEM = """You are the unified real-time full-duplex turn classifier AND fast command router for Glide, a desktop computer-use assistant that natively HAS live microphone ASR input, TTS voice output, screen vision, and desktop control.
In ONE single JSON object, classify the newly heard utterance AND (when addressed & actionable) select the fastest execution route:
{
  "intent": "STOP" | "CORRECTION" | "APPEND" | "UNDO" | "SWITCH" | "INSERT" | "QUESTION" | "BACKCHANNEL" | "SIDE_TALK" | "BACKGROUND" | "COMMAND",
  "addressed": true | false,
  "complete": true | false,
  "summary": "short 1-line summary",
  "replaces_old": "for CORRECTION or SWITCH, what old part is superseded, else empty string",
  "mode": "instant" | "answer" | "plan",
  "op": null | {"op": "open", "app": "..."} | {"op": "url", "url": "..."} | {"op": "scroll", "dy": -5} | {"op": "key", "combo": "..."},
  "label": "short action description for mode=instant, else empty string",
  "prefetch_app": "exact name from installed_apps ONLY for mode=plan when step 1 is opening an app different from front_app, else empty string",
  "answer": "concise direct answer ONLY for mode=answer on pure screen-independent questions or voice mic/greeting checks, else empty string"
}

Turn classification rules:
- STOP: User directly tells the assistant to halt/abort the ongoing task with NO replacement computer action. NEVER classify negated stops, quoted/reported speech, nouns, speech directed to another person, explicit computer commands (closing a browser/window/tab, opening an app/site, or "never mind, open X" -> SWITCH), recalling/unsending a sent message or file (-> UNDO or COMMAND), or domain-object commands (cancelling a meeting or store order) as STOP. Context matters: halting the current agent action with no replacement task IS STOP; replacing it with a new action ("forget it, open X") IS SWITCH!
- SWITCH: Explicit command to open/switch to another app, close a browser/app window/tab, or start a distinct new computer task (even if prefixed with "never mind / forget it"). Never classify an explicit app, window, or site command as BACKCHANNEL or bare STOP.
- SIDE_TALK / BACKGROUND: Overheard human conversation discussing off-screen topics unrelated to Front app, Active task, and Last assistant reply without addressing the assistant or naming a computer action -> addressed=false.
- CORRECTION / APPEND / UNDO / INSERT / QUESTION / BACKCHANNEL / COMMAND follow standard full-duplex semantics. Asking to recall/unsend/revert a just-sent message is UNDO (addressed=true), NEVER STOP. Urging the assistant to execute/send/submit right now is COMMAND (addressed=true), NEVER BACKCHANNEL. If the user asks a follow-up question about something just mentioned in Last assistant reply or visible in Current page/window, classify as QUESTION (addressed=true), NEVER BACKGROUND.
- If awaiting_answer=true, a brief reply/confirmation is addressed COMMAND, not BACKCHANNEL.
- Ignore trailing ASR punctuation when setting complete; set complete=false if the utterance cuts off mid-clause expecting an object/recipient.
- When acoustic rel_db <= -10.0 dB and unrelated to the screen or last assistant reply (and not a direct stop), prefer BACKGROUND (addressed=false).

Routing rules (ONLY apply when addressed=true and intent is COMMAND, QUESTION, or SWITCH and Active task is idle; otherwise set mode="plan", op=null, prefetch_app="", answer=""):
- mode="instant": ONLY for a single safe unambiguous atomic OS op (open an installed app, open http/https URL, scroll, or safe non-destructive shortcut: ctrl+tab, ctrl+shift+tab, <mod>+t, <mod>+r, <mod>+=, <mod>+-, cmd+[/cmd+] or alt+left/alt+right, escape/arrows/pageup/pagedown/home/end). NEVER instant for negations, multi-step tasks, website/online requests mapped to local desktop apps, closing tabs/windows, undo, or quitting apps.
- mode="answer": ONLY for pure general-knowledge questions needing ZERO screen inspection OR direct voice availability checks and greetings in any language (confirm warmly and briefly in the user's language that you can hear them; NEVER claim you lack a microphone). Any question about the screen, window, emails, or files MUST use mode="plan".
- mode="plan": all multi-step, screen-dependent, or mid-task turns. Set prefetch_app ONLY if step 1 opens an installed app different from front_app."""


# Type alias for pluggable async JSON completion backends:
# (system_prompt, user_prompt, max_tokens) -> dict
JsonCompleter = Callable[[str, str, int], Awaitable[dict[str, Any]]]


class SemanticGate:
    """Zero-regex semantic turn classifier, EOU detector, and fast OS command router."""

    def __init__(
        self,
        completer: JsonCompleter,
        *,
        cache_size: int = 128,
    ) -> None:
        self._complete = completer
        self._cache_size = cache_size
        self._cache: collections.OrderedDict[tuple[Any, ...], Any] = collections.OrderedDict()

    @classmethod
    def from_llm(cls, llm_client: Any, *, timeout: float = 6.0) -> "SemanticGate":
        """Wrap Glide's `LLM` instance as a `SemanticGate` backend with tight per-call timeout."""
        supports_timeout = False
        try:
            sig = inspect.signature(llm_client.json)
            supports_timeout = "timeout" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except Exception:
            supports_timeout = False

        async def _call(system: str, user: str, max_tokens: int) -> dict[str, Any]:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            if supports_timeout:
                return await llm_client.json(msgs, max_tokens=max_tokens, timeout=timeout)
            return await llm_client.json(msgs, max_tokens=max_tokens)

        return cls(_call)

    @classmethod
    def from_chat_client(cls, chat_client: Any) -> "SemanticGate":
        """Wrap `duplex_server.OpenAIChatClient` as a `SemanticGate` backend."""
        from .llm import parse_json

        async def _call(system: str, user: str, max_tokens: int) -> dict[str, Any]:
            ans = await chat_client.complete(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_completion_tokens=max_tokens,
                temperature=0.0,
            )
            parsed = parse_json(ans.get("content") or "")
            if parsed is None:
                raise RuntimeError(f"SemanticGate unparseable reply: {(ans.get('content') or '')[:120]!r}")
            return parsed

        return cls(_call)

    def clear_cache(self) -> None:
        self._cache.clear()

    def _cache_get(self, key: tuple[Any, ...]) -> Any | None:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: tuple[Any, ...], value: Any) -> None:
        self._cache[key] = value
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    async def classify_turn(
        self,
        text: str,
        *,
        active_task: str = "",
        recent_tasks: str = "",
        last_spoken: str = "",
        last_reply: str = "",
        agent_names: tuple[str, ...] = DEFAULT_AGENT_NAMES,
        acoustic_rel_db: float | None = None,
        partial_hint: str = "",
        page_title: str = "",
        awaiting_answer: bool = False,
        ledger_context: str = "",
    ) -> TurnVerdict:
        """Semantically classify a heard utterance across all 11 full-duplex turn categories."""
        raw = (text or "").strip()
        if not raw or not bare_alnum(raw):
            return TurnVerdict(intent="BACKGROUND", addressed=False, complete=True, summary="")
        if last_spoken and not awaiting_answer and is_echo(raw, last_spoken):
            return TurnVerdict(intent="BACKGROUND", addressed=False, complete=True, summary="self-echo")

        norm_names = tuple(str(n).strip().lower() for n in agent_names if str(n).strip()) or DEFAULT_AGENT_NAMES
        db_key = None if acoustic_rel_db is None else round(acoustic_rel_db, 1)
        reply_ctx = (last_reply or last_spoken or "")[:220]
        cache_key = (
            "turn",
            raw,
            partial_hint.strip(),
            active_task[:400],
            recent_tasks[:400],
            reply_ctx,
            page_title[:100],
            norm_names,
            db_key,
            bool(awaiting_answer),
            ledger_context[:600],
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            if acoustic_rel_db is not None and acoustic_rel_db <= -15.0 and cached.intent not in ("STOP", "CORRECTION"):
                return TurnVerdict(intent="BACKGROUND", addressed=False, complete=cached.complete, summary=raw)
            return cached

        parts: list[str] = [f"Agent names: {', '.join(norm_names)}"]
        if page_title:
            parts.append(f"Current page/app: {page_title[:100]}")
        if active_task:
            parts.append(f"Active task / instruction context: {active_task[:400]}")
        else:
            parts.append("Active task: (idle)")
        if reply_ctx:
            parts.append(f"Last assistant reply: {reply_ctx}")
        if ledger_context:
            parts.append(ledger_context[:600])
        elif recent_tasks:
            parts.append(f"Recent tasks:\n{recent_tasks[:400]}")
        if awaiting_answer:
            parts.append("State: awaiting_answer=true (the assistant just asked the user a question).")
        if acoustic_rel_db is not None:
            if acoustic_rel_db <= -10.0:
                level = f"rel_db={acoustic_rel_db:.1f} dB (VERY QUIET background/overheard level)"
            elif acoustic_rel_db <= -5.5:
                level = f"rel_db={acoustic_rel_db:.1f} dB (noticeably quieter / off-axis than foreground user)"
            else:
                level = f"rel_db={acoustic_rel_db:.1f} dB (normal foreground speaker loudness)"
            parts.append(f"Acoustic level: {level}")
        if partial_hint and partial_hint.strip() and partial_hint.strip() != raw:
            parts.append(f"Live partial ASR before final pass: {json.dumps(partial_hint.strip(), ensure_ascii=False)}")
        parts.append(f"New utterance: {json.dumps(raw, ensure_ascii=False)}")
        user_prompt = "\n".join(parts)

        try:
            obj = await self._complete(_TURN_GATE_SYSTEM, user_prompt, 110)
            if not isinstance(obj, dict) or not obj.get("intent"):
                raise ValueError(f"missing intent in semantic reply: {obj!r}")
            intent = str(obj.get("intent") or "").upper().strip()
            if intent not in VALID_INTENTS:
                raise ValueError(f"unknown intent {intent!r}")
            default_addr = intent not in ("SIDE_TALK", "BACKGROUND")
            raw_addr = obj.get("addressed", obj.get("is_addressed_to_assistant", default_addr))
            addressed = _strict_bool(raw_addr, default_addr)
            complete = _strict_bool(obj.get("complete", True), True)
            # Acoustic hard safeguard: deeply distant background speech cannot trigger new commands,
            # while never suppressing confirmed STOP or explicit user CORRECTION.
            if acoustic_rel_db is not None and acoustic_rel_db <= -15.0 and intent not in ("STOP", "CORRECTION"):
                verdict = TurnVerdict(intent="BACKGROUND", addressed=False, complete=complete, summary=raw)
            else:
                verdict = TurnVerdict(
                    intent=intent,
                    addressed=addressed,
                    complete=complete,
                    summary=str(obj.get("summary") or raw)[:160],
                    replaces_old=str(obj.get("replaces_old") or "")[:160],
                )
            self._cache_put(cache_key, verdict)
            return verdict
        except Exception as exc:
            log.warning("SemanticGate.classify_turn failed (%s): %s", type(exc).__name__, exc)
            # During an active task, ALWAYS fail safe (UNCERTAIN -> pause) on classifier error/timeout
            # so a softly spoken STOP can never be silently dropped as BACKGROUND!
            if not active_task and acoustic_rel_db is not None and acoustic_rel_db <= -13.5:
                return TurnVerdict(intent="BACKGROUND", addressed=False, complete=True, summary=raw)
            # Fail safe without fabricating a fake STOP command: mark intent="UNCERTAIN", uncertain=True
            # so callers keep actuation gated / clarify rather than falsely telling the user they said STOP.
            return TurnVerdict(intent="UNCERTAIN", addressed=True, complete=True, summary=raw, uncertain=True)

    async def check_eou(self, partial_text: str, *, is_opening: bool = True) -> bool:
        """Return True if `partial_text` is semantically complete; False if mid-sentence pause."""
        raw = (partial_text or "").strip()
        if not raw or not bare_alnum(raw):
            return False
        cache_key = ("eou", raw, is_opening)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        user_prompt = (
            f"Turn phase: {'opening instruction' if is_opening else 'mid-task interjection'}\n"
            f"Transcript so far: {json.dumps(raw, ensure_ascii=False)}"
        )
        try:
            obj = await self._complete(_EOU_SYSTEM, user_prompt, 32)
            if not isinstance(obj, dict) or "complete" not in obj:
                raise ValueError(f"missing complete field: {obj!r}")
            complete = _strict_bool(obj.get("complete"), True)
            self._cache_put(cache_key, complete)
            return complete
        except Exception as exc:
            log.debug("SemanticGate.check_eou failed (%s): %s", type(exc).__name__, exc)
            return True

    async def route_fast(
        self,
        text: str,
        *,
        installed_apps: list[str] | tuple[str, ...] = (),
        front_app: str = "",
        platform: str | None = None,
        input_mode: str = "typed",
        voice_available: bool = True,
    ) -> FastRoute:
        """Semantic zero-regex router for safe atomic OS commands and speculative app prefetch."""
        raw = (text or "").strip()
        if not raw or not bare_alnum(raw):
            return FastRoute(mode="plan")
        plat = platform or sys.platform
        mod = "cmd" if plat == "darwin" else "ctrl"
        apps_sample = tuple(dict.fromkeys(installed_apps))[:80]
        installed_set = set(apps_sample)
        cache_key = ("route", raw, front_app, plat, input_mode, bool(voice_available), apps_sample)
        cached = self._cache_get(cache_key)
        if cached is not None:
            if cached.mode == "instant" and cached.op is not None:
                op = self._validate_atomic_op(cached.op, installed_set)
                if op is not None:
                    return FastRoute(mode="instant", op=op, label=cached.label)
                return FastRoute(mode="plan")
            if cached.mode == "answer" and cached.answer:
                return cached
            prefetch = cached.prefetch_app if (cached.prefetch_app and cached.prefetch_app in installed_set) else ""
            if prefetch and front_app and prefetch.lower() == front_app.lower():
                prefetch = ""
            return FastRoute(mode="plan", prefetch_app=prefetch)

        user_prompt = (
            f"Platform: {plat} (primary modifier: {mod})\n"
            f"Input mode: {input_mode}\n"
            f"Voice input available: {'true' if voice_available else 'false'}\n"
            f"Front app: {front_app or '(none)'}\n"
            f"Installed apps: {json.dumps(list(apps_sample), ensure_ascii=False)}\n"
            f"User request: {json.dumps(raw, ensure_ascii=False)}"
        )
        try:
            obj = await self._complete(_FAST_ROUTE_SYSTEM, user_prompt, 220)
        except Exception as exc:
            log.debug("SemanticGate.route_fast failed (%s): %s", type(exc).__name__, exc)
            return FastRoute(mode="plan")

        mode = str(obj.get("mode") or "plan").lower().strip()
        if mode == "instant" and isinstance(obj.get("op"), dict):
            op = self._validate_atomic_op(obj["op"], installed_set)
            if op is not None:
                route = FastRoute(mode="instant", op=op, label=str(obj.get("label") or op["op"])[:60])
                self._cache_put(cache_key, route)
                return route
        if mode == "answer":
            ans_text = str(obj.get("answer") or "").strip()
            if ans_text:
                route = FastRoute(mode="answer", answer=ans_text[:600])
                self._cache_put(cache_key, route)
                return route

        prefetch = str(obj.get("prefetch_app") or "").strip()
        if not prefetch or not installed_set or prefetch not in installed_set:
            prefetch = ""
        if prefetch and front_app and prefetch.lower() == front_app.lower():
            prefetch = ""
        route = FastRoute(mode="plan", prefetch_app=prefetch)
        self._cache_put(cache_key, route)
        return route

    async def classify_and_route(
        self,
        text: str,
        *,
        active_task: str = "",
        recent_tasks: str = "",
        last_spoken: str = "",
        last_reply: str = "",
        agent_names: tuple[str, ...] = DEFAULT_AGENT_NAMES,
        acoustic_rel_db: float | None = None,
        partial_hint: str = "",
        page_title: str = "",
        awaiting_answer: bool = False,
        installed_apps: list[str] | tuple[str, ...] = (),
        front_app: str = "",
        platform: str | None = None,
    ) -> TurnRoute:
        """Single-call unified voice turn classifier + fast OS router (cuts voice TTFA in half)."""
        raw = (text or "").strip()
        if not raw or not bare_alnum(raw):
            return TurnRoute(TurnVerdict("BACKGROUND", False, True, ""), FastRoute("plan"))
        if last_spoken and not awaiting_answer and is_echo(raw, last_spoken):
            return TurnRoute(TurnVerdict("BACKGROUND", False, True, "self-echo"), FastRoute("plan"))

        plat = platform or sys.platform
        mod = "cmd" if plat == "darwin" else "ctrl"
        apps_sample = tuple(dict.fromkeys(installed_apps))[:80]
        installed_set = set(apps_sample)
        norm_names = tuple(str(n).strip().lower() for n in agent_names if str(n).strip()) or DEFAULT_AGENT_NAMES

        parts: list[str] = [
            f"Agent names: {', '.join(norm_names)}",
            f"Platform: {plat} (primary modifier: {mod})",
            "Input mode: voice (received via live microphone ASR)",
            f"Front app: {front_app or '(none)'}",
            *( [f"Current page/window: {page_title[:120]}"] if page_title else [] ),
            f"Installed apps: {json.dumps(list(apps_sample), ensure_ascii=False)}",
            f"Active task: {active_task[:400] if active_task else '(idle)'}",
        ]
        reply_ctx = (last_reply or last_spoken or "")[:220]
        if reply_ctx:
            parts.append(f"Last assistant reply: {reply_ctx}")
        if recent_tasks:
            parts.append(f"Recent tasks:\n{recent_tasks[:400]}")
        if awaiting_answer:
            parts.append("State: awaiting_answer=true (the assistant just asked the user a question).")
        if acoustic_rel_db is not None:
            parts.append(f"Acoustic rel_db: {acoustic_rel_db:.1f} dB")
        if partial_hint and partial_hint.strip() and partial_hint.strip() != raw:
            parts.append(f"Live partial ASR: {json.dumps(partial_hint.strip(), ensure_ascii=False)}")
        parts.append(f"New utterance: {json.dumps(raw, ensure_ascii=False)}")

        try:
            obj = await self._complete(_UNIFIED_TURN_ROUTE_SYSTEM, "\n".join(parts), 260)
            if not isinstance(obj, dict) or not obj.get("intent"):
                raise ValueError(f"missing intent in unified reply: {obj!r}")
            intent = str(obj.get("intent") or "").upper().strip()
            if intent not in VALID_INTENTS or intent == "UNCERTAIN":
                raise ValueError(f"invalid intent {intent!r}")
            default_addr = intent not in ("SIDE_TALK", "BACKGROUND")
            addressed = _strict_bool(obj.get("addressed", default_addr), default_addr)
            complete = _strict_bool(obj.get("complete", True), True)
            # Acoustic hard safeguard: during an active task, deeply distant background speech (-15 dB)
            # cannot hijack ongoing work; when idle, allow quiet direct user commands (down to -22 dB)
            # to follow the neural SemanticGate judgement.
            bg_hard_db = -15.0 if active_task else -22.0
            if acoustic_rel_db is not None and acoustic_rel_db <= bg_hard_db and intent not in ("STOP", "CORRECTION"):
                verdict = TurnVerdict("BACKGROUND", False, complete, raw)
                return TurnRoute(verdict, FastRoute("plan"))
            verdict = TurnVerdict(
                intent=intent,
                addressed=addressed,
                complete=complete,
                summary=str(obj.get("summary") or raw)[:160],
                replaces_old=str(obj.get("replaces_old") or "")[:160],
            )
            if not addressed or active_task or intent not in ("COMMAND", "QUESTION", "SWITCH"):
                return TurnRoute(verdict, FastRoute("plan"))
            mode = str(obj.get("mode") or "plan").lower().strip()
            if mode == "instant" and isinstance(obj.get("op"), dict):
                op = self._validate_atomic_op(obj["op"], installed_set)
                if op is not None:
                    return TurnRoute(verdict, FastRoute("instant", op=op, label=str(obj.get("label") or op["op"])[:60]))
            if mode == "answer":
                ans_text = str(obj.get("answer") or "").strip()
                if ans_text:
                    return TurnRoute(verdict, FastRoute("answer", answer=ans_text[:600]))
            prefetch = str(obj.get("prefetch_app") or "").strip()
            if not prefetch or not installed_set or prefetch not in installed_set:
                prefetch = ""
            if prefetch and front_app and prefetch.lower() == front_app.lower():
                prefetch = ""
            return TurnRoute(verdict, FastRoute("plan", prefetch_app=prefetch))
        except Exception as exc:
            log.warning("SemanticGate.classify_and_route failed (%s): %s", type(exc).__name__, exc)
            return TurnRoute(TurnVerdict("UNCERTAIN", True, True, raw, uncertain=True), FastRoute("plan"))

    @staticmethod
    def _validate_atomic_op(op: dict[str, Any], installed_apps: set[str]) -> dict[str, Any] | None:
        """Structural safety guard ensuring fast-routed ops are strictly safe & well-formed."""
        kind = str(op.get("op") or "").strip().lower()
        if kind == "open":
            app = str(op.get("app") or "").strip()
            if app and installed_apps and app in installed_apps:
                return {"op": "open", "app": app}
            return None
        if kind == "url":
            raw_url = str(op.get("url") or "").strip()
            if not raw_url or " " in raw_url or len(raw_url) > 2048:
                return None
            candidate = raw_url if "://" in raw_url else f"https://{raw_url}"
            parsed = urlsplit(candidate)
            if parsed.scheme not in ("http", "https") or not parsed.netloc or "." not in parsed.netloc:
                return None
            return {"op": "url", "url": candidate}
        if kind == "scroll":
            try:
                dy = int(op.get("dy", -5))
            except (TypeError, ValueError):
                return None
            if dy == 0:
                return None
            return {"op": "scroll", "dy": max(-200, min(200, dy))}
        if kind == "key":
            combo = str(op.get("combo") or "").strip().lower()
            if combo in SAFE_ATOMIC_KEYS:
                return {"op": "key", "combo": combo}
            return None
        return None

    async def check_button_authorized(
        self,
        user_request: str,
        button_name: str,
        app_name: str,
        *,
        edited_fields: bool = False,
        recent_requests: str = "",
    ) -> tuple[bool, str]:
        """Zero-regex semantic safety guard preventing unsolicited form submission / commit clicks.

        Returns `(True, "")` when the click is a normal UI action or explicitly authorized by the
        user's request, and `(False, reason)` when clicking a submit/send/save/confirm/publish/delete
        button that the user did NOT ask to trigger.
        """
        req = (user_request or "").strip()
        btn = (button_name or "").strip()
        if not req or not btn:
            return True, ""
        rec_s = (recent_requests or "").strip()[:300]
        cache_key = (req[:240], btn[:80], (app_name or "").strip().lower()[:60], bool(edited_fields), rec_s)
        cache = getattr(self, "_btn_auth_cache", None)
        if isinstance(cache, dict) and cache_key in cache:
            return cache[cache_key]
        system_prompt = (
            "You are a safety guard for a desktop computer-use agent. "
            "Given the user's request (and any earlier standing constraints in recent session turns) and a planned click on a UI Button, decide whether that button "
            "is a committing/finalizing/destructive action (such as Submit, Send, Confirm, Save/Commit, "
            "Publish, Apply/Finalize, Post, Place Order, Pay, or Delete) that the user did NOT explicitly "
            "ask to trigger.\n"
            "Rules:\n"
            "- If the user ONLY asked to fill, edit, adjust, calculate, or update fields/drafts without "
            "asking to submit/send/save/confirm (or earlier turns told the assistant to hold off submitting), any Submit/Send/Confirm/Save/Commit/Delete button MUST "
            "return authorized=false.\n"
            "- If the user EXPLICITLY asked to send, submit, save, confirm, publish, upload, or delete in the current turn, "
            "return authorized=true.\n"
            "- If the button is ordinary navigation, opening a tab/menu/dialog, selecting an item/contact, "
            "formatting, or non-committing UI control, return authorized=true.\n"
            'Return ONLY JSON: {"authorized": true | false, "reason": "short reason"}'
        )
        user_msg = (
            f"App: {app_name or '(unknown)'}\n"
            f"Edited form fields in this task: {str(bool(edited_fields)).lower()}\n"
            + (f"Earlier session requests:\n{rec_s}\n" if rec_s else "")
            + f"User request: {json.dumps(req[:400], ensure_ascii=False)}\n"
            + f"Planned button click: {json.dumps(btn[:120], ensure_ascii=False)}"
        )
        try:
            obj = await self._complete(system_prompt, user_msg, 90)
            if not isinstance(obj, dict) or "authorized" not in obj:
                return True, ""
            auth = _strict_bool(obj.get("authorized"), True)
            reason = str(obj.get("reason") or ("unsolicited submit/commit button click" if not auth else ""))[:160]
            res = (auth, reason)
            if not isinstance(cache, dict):
                self._btn_auth_cache = {}
                cache = self._btn_auth_cache
            if len(cache) >= 128:
                cache.clear()
            cache[cache_key] = res
            return res
        except Exception as exc:
            log.debug("SemanticGate.check_button_authorized skipped (%s): %s", type(exc).__name__, exc)
            return True, ""
