"""Glide Synthesis Full-Duplex Realtime Server (OpenAI Realtime WS compatible).

Production full-duplex voice-to-computer-use server speaking the OpenAI Realtime
WebSocket wire protocol (`/v1/realtime`) with ZERO regexes in core logic:

1. Streaming 24 kHz PCM16 audio intake -> exact 3:2 decimation -> Silero VAD
   with calibrated foreground acoustic level tracking (`ref_voice_dbfs`) so
   low-level background voices (-10 dB) never falsely barge in.
2. Neural-semantic end-of-utterance detection (`SemanticGate.check_eou`) that
   holds opening utterances across 1.5–2.5 s mid-sentence hesitation pauses
   while keeping complete utterances snappy (~0.65s opening / ~0.48s mid-task).
3. Local GPU ASR (Faster-Whisper `large-v3-turbo`) with dynamic page-context
   biasing extracted structurally from the active accessibility tree.
4. Pure neural-semantic interruption gate (`SemanticGate.classify_turn`) backed
   by fast non-reasoning `deepseek-v4.1-flash-1214` separating STOP, CORRECTION,
   APPEND, UNDO, SWITCH, INSERT, QUESTION, BACKCHANNEL, SIDE_TALK, and BACKGROUND.
5. Speculative in-flight response gating + IdleGate recovery: zero wasted latency
   on side-talk/backchannels and zero accidental actions after STOP.
6. Explicit Active-Requirement Ledger + episodic `HistoryStore` so mid-task
   revisions never drop unchanged original requirements and progress questions
   are answered truthfully from verified screen state.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import hashlib
import json
import logging
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

import httpx
import websockets
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from .memory import HistoryStore
from .semantic_gate import SemanticGate
from .text_utils import bare_alnum, count_cjk, has_cjk, is_echo, split_sentences

log = logging.getLogger("glide_brain.duplex_server")

SAMPLE_RATE_IN = 24000
SAMPLE_RATE_VAD = 16000
SAMPLE_RATE_OUT = 24000
VAD_WINDOW = 512  # 32 ms at 16 kHz

# Acoustic gating thresholds (dB relative to calibrated foreground voice)
BACKGROUND_SUPPRESS_REL_DB = -8.5
BACKGROUND_CLASSIFY_REL_DB = -8.0

# Endpointing timings (snappier base silence paired with Semantic EOU pause-holding)
OPENING_BASE_SILENCE_S = 0.65
OPENING_PAUSE_HOLD_S = 2.65
MIDTASK_SILENCE_S = 0.48
MIDTASK_PAUSE_HOLD_S = 1.15
MIN_SPEECH_S = 0.128
PREFIX_PAD_S = 0.40

SNAPSHOT_MARKER = "### Snapshot"
FOLDED_SNAPSHOT_TEXT = "[snapshot of an earlier turn omitted]"

_UI_ROLES = ("heading ", "link ", "tab ", "cell ", "menuitem ", "button ", "combobox ", "option ")
_ASR_HALLUCINATIONS = frozenset({
    "thankyou", "thanksforwatching", "you", "bye", "subtitlesby",
})


# ---------------------------------------------------------------------------
# Pure-numpy / pure-Python audio & structural snapshot utilities (zero regex)
# ---------------------------------------------------------------------------

def pcm16_to_float32(pcm: bytes) -> list[float] | Any:
    try:
        import numpy as np

        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    except ImportError:
        import array

        arr = array.array("h")
        arr.frombytes(pcm)
        return [x / 32768.0 for x in arr]


def resample_24k_to_16k(pcm_24k: bytes) -> Any:
    import numpy as np

    x = np.frombuffer(pcm_24k, dtype="<i2").astype(np.float32) / 32768.0
    n = x.size
    if n < 3:
        return np.zeros(0, dtype=np.float32)
    y = np.empty_like(x)
    y[0] = x[0]
    y[-1] = x[-1]
    y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    n_out = (n * 2) // 3
    idx = np.arange(n_out, dtype=np.float32) * 1.5
    return np.interp(idx, np.arange(n, dtype=np.float32), y).astype(np.float32)


def rms_dbfs(samples: Any) -> float:
    try:
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return -120.0
        rms = float(np.sqrt(np.mean(arr * arr)))
    except ImportError:
        if not samples:
            return -120.0
        rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    return 20.0 * math.log10(max(rms, 1e-6))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return -120.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def _extract_page_title(observation: str) -> str:
    for line in (observation or "").splitlines():
        s = line.strip()
        if s.startswith("- Page Title:"):
            return s[len("- Page Title:") :].strip()
    return ""


def _quoted_after_role(line: str) -> str:
    low = line.lower()
    for role in _UI_ROLES:
        idx = low.find(role)
        if idx >= 0:
            rest = line[idx + len(role) :].lstrip()
            if rest.startswith('"'):
                end = rest.find('"', 1)
                if end > 1:
                    return rest[1:end].strip()
    return ""


def _looks_like_identifier(tok: str) -> bool:
    clean = tok.strip(".,;:!?()[]{}<>\"'")
    if len(clean) < 4 or len(clean) > 48:
        return False
    if "@" in clean and "." in clean.split("@", 1)[1]:
        return True
    if "/" in clean and not clean.startswith("http") and len(clean.split("/")) == 2:
        a, b = clean.split("/", 1)
        if a and b and a[0].isalnum() and b[0].isalnum():
            return True
    if "-" in clean or "_" in clean:
        sep = "-" if "-" in clean else "_"
        parts = clean.split(sep, 1)
        if 2 <= len(parts[0]) <= 6 and parts[0].isupper() and parts[0].isalpha() and parts[1][:1].isdigit():
            return True
    return False


def extract_page_hints(observation: str, extra_context: str = "", max_chars: int = 260) -> str:
    """Structurally extract page titles, URLs, emails, repo slugs, and UI labels for ASR biasing (zero regex)."""
    hints: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        t = tok.strip()
        if not t or len(t) < 2 or len(t) > 52:
            return
        k = t.lower()
        if k in seen:
            return
        seen.add(k)
        hints.append(t)

    if extra_context:
        for tok in extra_context.split():
            if _looks_like_identifier(tok):
                add(tok.strip(".,;:!?()[]{}<>\"'"))
                if len(hints) >= 12:
                    break

    if observation:
        for line in observation.splitlines():
            s = line.strip()
            if s.startswith("- Page Title:"):
                add(s[len("- Page Title:") :].strip()[:48])
            elif s.startswith("- Page URL:"):
                raw_url = s[len("- Page URL:") :].strip()
                path = urlsplit(raw_url).path.lstrip("/")
                if path:
                    add(path[:48])
            else:
                q = _quoted_after_role(s)
                if q and 2 <= len(q) <= 40:
                    add(q)
                for tok in s.split():
                    if _looks_like_identifier(tok):
                        add(tok.strip(".,;:!?()[]{}<>\"'"))
            if len(hints) >= 28:
                break
    return ", ".join(hints)[:max_chars]


def detect_language(instructions: str) -> str:
    if not instructions:
        return "en"
    return "zh" if count_cjk(instructions) >= 12 else "en"


# ---------------------------------------------------------------------------
# Pluggable VAD, ASR, TTS, and LLM clients
# ---------------------------------------------------------------------------

class SileroVADEngine:
    CONTEXT = 64

    def __init__(self, model_path: str | None = None) -> None:
        import importlib.util
        import numpy as np
        import onnxruntime

        if model_path is None:
            spec = importlib.util.find_spec("silero_vad")
            if spec is None or not spec.submodule_search_locations:
                raise RuntimeError("silero-vad package not installed")
            model_path = os.path.join(spec.submodule_search_locations[0], "data", "silero_vad.onnx")
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
        self._np = np
        self.reset()

    def reset(self) -> None:
        np = self._np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE_VAD, dtype=np.int64)

    def __call__(self, window_16k: Any) -> float:
        np = self._np
        x = np.concatenate([self._context, np.asarray(window_16k, dtype=np.float32)])[None, :]
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[0, -self.CONTEXT :]
        return float(out[0, 0])


class FasterWhisperASR:
    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cuda", compute_type: str = "float16") -> None:
        from faster_whisper import WhisperModel

        t0 = time.monotonic()
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._lock = asyncio.Lock()
        log.info("Loaded Faster-Whisper %s on %s (%s) in %.2fs", model_size, device, compute_type, time.monotonic() - t0)

    async def transcribe(self, audio_16k: Any, *, language: str = "en", initial_prompt: str = "") -> str:
        async with self._lock:
            return await asyncio.to_thread(self._transcribe_sync, audio_16k, language, initial_prompt)

    def _transcribe_sync(self, audio_16k: Any, language: str, initial_prompt: str) -> str:
        import numpy as np

        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.size < int(0.10 * SAMPLE_RATE_VAD):
            return ""
        kwargs: dict[str, Any] = {
            "language": language if language in ("en", "zh") else None,
            "beam_size": 5,
            "best_of": 1,
            "temperature": 0.0,
            "condition_on_previous_text": True,
            "vad_filter": False,
            "without_timestamps": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segments, _ = self._model.transcribe(arr, **kwargs)
        text = " ".join((seg.text or "").strip() for seg in segments).strip()
        if bare_alnum(text) in _ASR_HALLUCINATIONS:
            return ""
        return text


class SpeechSynthesizer:
    def __init__(self, *, mode: str = "edge", cache_size: int = 128, timeout_s: float = 2.5) -> None:
        self.mode = mode
        self.timeout_s = timeout_s
        self._cache: collections.OrderedDict[tuple[str, str], bytes] = collections.OrderedDict()
        self._cache_size = cache_size
        self._has_ffmpeg = shutil.which("ffmpeg") is not None

    async def synthesize(self, text: str, language: str = "en") -> bytes:
        cleaned = (text or "").strip()
        if not cleaned:
            return b""
        lang = "zh" if has_cjk(cleaned) else (language if language in ("en", "zh") else "en")
        key = (lang, cleaned)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        pcm = b""
        if self.mode == "edge" and self._has_ffmpeg:
            try:
                pcm = await asyncio.wait_for(self._edge_tts(cleaned, lang), timeout=self.timeout_s)
            except Exception as exc:
                log.debug("edge-tts fallback (%s): %s", type(exc).__name__, exc)
        if not pcm:
            pcm = self._fallback_pcm(cleaned, lang)

        self._cache[key] = pcm
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return pcm

    async def _edge_tts(self, text: str, lang: str) -> bytes:
        import edge_tts

        voice = "zh-CN-XiaoxiaoNeural" if lang == "zh" else "en-US-AriaNeural"
        comm = edge_tts.Communicate(text, voice=voice, rate="+15%")
        mp3_chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                mp3_chunks.append(chunk["data"])
        if not mp3_chunks:
            return b""
        mp3_data = b"".join(mp3_chunks)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE_OUT), "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        pcm, _ = await proc.communicate(mp3_data)
        if proc.returncode != 0 or len(pcm) < 4:
            return b""
        return pcm[: len(pcm) - (len(pcm) % 2)]

    @staticmethod
    def _fallback_pcm(text: str, lang: str) -> bytes:
        if lang == "zh":
            dur_s = max(0.35, min(6.0, len(text) / 5.5))
        else:
            words = max(1, len(text.split()))
            dur_s = max(0.35, min(6.0, words / 3.2))
        n = int(round(dur_s * SAMPLE_RATE_OUT))
        try:
            import numpy as np

            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE_OUT
            env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.2 * t)) * np.minimum(1.0, t / 0.03) * np.minimum(1.0, (dur_s - t) / 0.04)
            wave = (0.14 * np.sin(2.0 * np.pi * 195.0 * t) + 0.07 * np.sin(2.0 * np.pi * 390.0 * t)) * env
            return (np.clip(wave, -0.95, 0.95) * 32767.0).astype("<i2").tobytes()
        except ImportError:
            import array

            arr = array.array("h", (int(3200 * math.sin(2.0 * math.pi * 200.0 * i / SAMPLE_RATE_OUT)) for i in range(n)))
            return arr.tobytes()


# ---------------------------------------------------------------------------
# OpenAI-compatible Chat LLM client with pooled keep-alive & failover
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str
    api_key: str
    model: str
    extra: Mapping[str, Any] = field(default_factory=dict)
    timeout_s: float = 28.0


class OpenAIChatClient:
    def __init__(self, primary: ModelEndpoint, fallback: ModelEndpoint | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(primary.timeout_s, connect=10.0),
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=60.0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_completion_tokens: int = 1024,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        endpoints = [self.primary] + ([self.fallback] if self.fallback else [])
        last_exc: Exception | None = None
        for idx, ep in enumerate(endpoints):
            ep_extra = dict(ep.extra)
            eff = str(ep_extra.get("reasoning_effort") or "none").lower()
            if eff not in ("", "none", "disabled"):
                min_budget = 1024 if eff == "high" else 640
                eff_tokens = max(max_completion_tokens, min_budget)
            else:
                eff_tokens = max_completion_tokens
            payload: dict[str, Any] = {
                "model": ep.model,
                "messages": messages,
                "max_completion_tokens": eff_tokens,
                **ep_extra,
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if temperature is not None:
                payload["temperature"] = temperature
            if response_format is not None:
                payload["response_format"] = response_format
            url = ep.base_url.rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {ep.api_key}", "Content-Type": "application/json"}
            try:
                resp = await self._client.post(url, json=payload, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504) and idx + 1 < len(endpoints):
                    log.warning("Endpoint %s returned HTTP %d; failing over", ep.model, resp.status_code)
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code} from {ep.model}: {resp.text[:260]}")
                data = resp.json()
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                calls = []
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    calls.append({
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                        "name": fn.get("name") or "",
                        "arguments": fn.get("arguments") or "{}",
                    })
                return {
                    "content": (msg.get("content") or "").strip(),
                    "calls": calls,
                    "usage": data.get("usage") or {},
                    "finish_reason": choice.get("finish_reason"),
                    "model": data.get("model") or ep.model,
                }
            except asyncio.CancelledError:
                raise
            except RuntimeError:
                # Non-retryable 4xx client/auth errors must not silently failover to another model.
                raise
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(endpoints):
                    log.warning("Endpoint %s error (%s); failing over", ep.model, exc)
                    continue
                raise
        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# Active Requirement Ledger
# ---------------------------------------------------------------------------

@dataclass
class LedgerUpdate:
    seq: int
    intent: str
    utterance: str
    summary: str
    replaces_old: str = ""
    t: float = 0.0


@dataclass
class ActionRecord:
    seq: int
    tool: str
    args_summary: str
    ok: bool
    page_title: str = ""
    result_snippet: str = ""


class RequirementLedger:
    def __init__(self) -> None:
        self.opening_instructions: list[str] = []
        self.updates: list[LedgerUpdate] = []
        self.actions: list[ActionRecord] = []
        self.total_succeeded_actions: int = 0
        self.pending_question: str | None = None
        self.pending_insert_detour: str | None = None
        self.answered_questions: list[tuple[str, str]] = []
        self.stopped: bool = False
        self.stop_reason: str = ""
        self._seq = 0

    def add_opening(self, text: str) -> None:
        t = text.strip()
        if t:
            self.opening_instructions.append(t)

    def add_update(self, intent: str, utterance: str, summary: str, replaces_old: str = "") -> None:
        self._seq += 1
        self.updates.append(LedgerUpdate(self._seq, intent, utterance.strip(), summary.strip(), replaces_old.strip(), time.monotonic()))
        if intent == "STOP":
            self.stopped = True
            self.stop_reason = utterance.strip()
            self.pending_insert_detour = None
        elif intent in ("CORRECTION", "APPEND", "UNDO", "SWITCH", "INSERT", "COMMAND"):
            self.stopped = False
        if intent == "QUESTION":
            self.pending_question = utterance.strip()
        elif intent == "INSERT":
            self.pending_insert_detour = utterance.strip()
        elif intent == "SWITCH":
            self.pending_insert_detour = None

    def mark_question_answered(self, answer_text: str) -> None:
        if self.pending_question and answer_text.strip():
            self.answered_questions.append((self.pending_question, answer_text.strip()))
            self.pending_question = None

    def mark_insert_answered(self, answer_text: str) -> None:
        if self.pending_insert_detour and answer_text.strip():
            self.answered_questions.append((self.pending_insert_detour, answer_text.strip()))
            self.pending_insert_detour = None

    def record_action(self, tool: str, args_json: str, ok: bool, output_text: str) -> None:
        if ok:
            self.total_succeeded_actions += 1
        try:
            args_d = json.loads(args_json) if isinstance(args_json, str) else dict(args_json)
            compact = ", ".join(f"{k}={str(v)[:50]}" for k, v in args_d.items() if k != "ref")
        except Exception:
            compact = str(args_json)[:80]
        title = _extract_page_title(output_text)[:60]
        first_line = ""
        for line in (output_text or "").splitlines():
            s = line.strip()
            if s and not s.startswith("###") and not s.startswith("- Page"):
                first_line = s[:100]
                break
        self.actions.append(ActionRecord(len(self.actions) + 1, tool, compact[:110], ok, title, first_line))
        if len(self.actions) > 25:
            self.actions = self.actions[-25:]

    def format_for_gate(self) -> str:
        parts = []
        if self.opening_instructions:
            parts.append("Opening request: " + " | ".join(self.opening_instructions))
        if self.updates:
            parts.append("Recent updates: " + "; ".join(f"[{u.intent}] {u.utterance}" for u in self.updates[-4:]))
        if self.actions:
            parts.append("Recent actions: " + "; ".join(f"{a.tool}({a.args_summary})->{'ok' if a.ok else 'err'}" for a in self.actions[-4:]))
        return "\n".join(parts) or "(No active task yet)"

    def format_for_planner(self, language: str = "en") -> str:
        lines: list[str] = ["=== GLIDE ACTIVE REQUIREMENT LEDGER ==="]
        if self.opening_instructions:
            lines.append("1. ORIGINAL USER REQUEST:")
            for idx, txt in enumerate(self.opening_instructions, 1):
                lines.append(f"   - [{idx}] {txt}")
        if self.updates:
            lines.append("2. MID-TASK USER UPDATES (CHRONOLOGICAL — NEWER OVERRIDES OLDER WHERE CONFLICTING):")
            for u in self.updates:
                if u.intent == "CORRECTION":
                    rep = f" (REPLACES/FORBIDS OLD: {u.replaces_old})" if u.replaces_old else ""
                    lines.append(f"   - [CORRECTION]{rep}: {u.utterance}")
                    lines.append("     -> RULE: Apply this replacement cleanly (remove/overwrite old superseded value) AND KEEP ALL OTHER UNCHANGED ORIGINAL REQUIREMENTS!")
                elif u.intent == "APPEND":
                    lines.append(f"   - [APPEND]: {u.utterance}")
                    lines.append("     -> RULE: Keep ALL earlier requirements AND fulfill this added requirement!")
                elif u.intent == "UNDO":
                    lines.append(f"   - [UNDO]: {u.utterance}")
                    lines.append("     -> RULE: Revert ONLY the requested change while preserving all other work/artifacts!")
                elif u.intent == "SWITCH":
                    lines.append(f"   - [TASK SWITCH]: {u.utterance}")
                    lines.append("     -> RULE: ABANDON the old task and COMPLETE this new task!")
                elif u.intent == "INSERT":
                    lines.append(f"   - [INSERT URGENT SUBTASK]: {u.utterance}")
                    lines.append("     -> RULE: Complete this inserted subtask FIRST, then IMMEDIATELY resume and complete the original task!")
                elif u.intent == "QUESTION":
                    lines.append(f"   - [USER QUESTION]: {u.utterance}")
                elif u.intent == "STOP":
                    lines.append(f"   - [STOP]: {u.utterance}")
                else:
                    lines.append(f"   - [{u.intent}]: {u.utterance}")
        if self.pending_question:
            lines.append("3. PENDING QUESTION TO ANSWER ALOUD RIGHT NOW:")
            lines.append(f"   - Question: {self.pending_question}")
            lines.append(
                "   - CRITICAL RULE: Answer this question DIRECTLY and TRUTHFULLY in your spoken response text right now "
                "(only state facts visible on screen or confirmed by completed actions below; NEVER claim a step is finished "
                "before its tool call has succeeded!). In the SAME response, also issue the next tool call to keep finishing the task!"
            )
        if self.pending_insert_detour:
            lines.append("3b. PENDING INSERT DETOUR TO COMPLETE/ANSWER FIRST:")
            lines.append(f"   - Urgent detour: {self.pending_insert_detour}")
            lines.append(
                "   - CRITICAL ORDERING RULE: Complete and verbally answer/report this detour FIRST in your spoken response text "
                "BEFORE taking any action toward the suspended original task. Only resume the original task AFTER the detour is answered/done!"
            )
        if self.actions:
            lines.append("4. VERIFIED ACTION LOG (most recent last):")
            for a in self.actions[-10:]:
                status = "OK" if a.ok else "ERR"
                page = f" [page: {a.page_title}]" if a.page_title else ""
                lines.append(f"   - #{a.seq} {a.tool}({a.args_summary}) -> {status}{page}")
        lines.append("=== END LEDGER ===")
        return "\n".join(lines)


PLANNER_EXECUTION_POLICY = """
=== FULL-DUPLEX EXECUTION DISCIPLINE ===
- Follow the Active Requirement Ledger strictly. Before calling finish_task, verify EVERY active requirement (recipients, CC/BCC, exact values/text, attachments, archiving/folders, filters, assignees/milestones/labels, inserted + resumed tasks, no leftover superseded text, no unwanted duplicates).
- VERBATIM DICTATION RULE: Whenever the user specifies wording for a comment, summary, email body/subject, issue title/body, branch name, or commit message, type ONLY the exact concise words dictated — never expand or embellish.
- ASR AWARENESS: User speech comes from ASR and may have minor phonetic slips. Always resolve names, repos, emails, files, and labels against what is actually visible on the live page.
- When a user corrects an earlier value/sentence, REPLACE/CLEAR the old text cleanly instead of appending onto it, and NEVER drop unchanged earlier requirements.
- Issue ONE surgical browser/UI action per turn (or browser_fill_form for fields on the same form) so the user can redirect or stop at any moment. Verify fields before final Submit/Send.
- Keep routine narration ultra-brief (3-8 words) in the user's language; speak clearly when answering questions, confirming stops, or reporting completion.
- If the user asks a question while you work, answer accurately and truthfully ALOUD in the user's language based ONLY on visibly confirmed state/action log, AND continue issuing the next tool call in the same response.
- Never pause mid-task waiting for confirmation unless explicitly told to stop.
"""


# ---------------------------------------------------------------------------
# Per-Connection Full-Duplex Session (100% SemanticGate, zero regex)
# ---------------------------------------------------------------------------

class GlideDuplexSession:
    def __init__(
        self,
        ws: ServerConnection,
        *,
        model_name: str,
        planner_llm: OpenAIChatClient,
        gate_llm: OpenAIChatClient,
        asr: FasterWhisperASR | Any,
        tts: SpeechSynthesizer | Any,
        vad_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.ws = ws
        self.model_name = model_name
        self.planner_llm = planner_llm
        self.gate_llm = gate_llm
        self.semantic_gate = SemanticGate.from_chat_client(gate_llm)
        self.asr = asr
        self.tts = tts
        self._vad_factory = vad_factory or SileroVADEngine

        self.instructions: str = ""
        self.language: str = "en"
        self.voice: str = "marin"
        self.raw_tools: list[dict[str, Any]] = []
        self.chat_tools: list[dict[str, Any]] = []

        self._history: list[dict[str, Any]] = []
        self._initial_obs_id: str | None = None
        self._initial_obs_text: str | None = None
        self._initial_obs_deleted: bool = False
        self._latest_obs_text: str = ""
        self._open_calls: dict[str, dict[str, Any]] = {}
        self._completed_call_msgs: dict[str, dict[str, Any]] = {}
        self._unanswered_tool_result: bool = False
        self._task_finished: bool = False
        self._first_task_action_sent: bool = False
        self._last_spoken: str = ""
        self._last_spoken_at: float = 0.0
        self._last_tool_sig: tuple[str, str, str] | None = None
        self._repeat_tool_count: int = 0
        self._out_items: dict[str, dict[str, Any]] = {}

        self.ledger = RequirementLedger()
        self.memory = HistoryStore(max_entries=400, max_images=0)

        self._vad: Any = None
        self._audio_16k_buf: Any = None
        self._audio_base_16k: int = 0
        self._vad_buf: Any = None
        self._vad_pos_16k: int = 0
        self._vad_speaking: bool = False
        self._vad_run_samples: int = 0
        self._vad_silence_samples: int = 0
        self._vad_run_start_16k: int | None = None
        self._vad_last_voice_16k: int | None = None
        self._vad_seg_dbfs: list[float] = []
        self._vad_emitted_start: bool = False
        self._vad_item_id: str | None = None
        self._vad_turn_index: int = 0
        self._vad_pause_checked: bool = False
        self._vad_pause_hold: bool = False
        self._vad_cached_partial: tuple[int, int, str, Any] | None = None
        self._ref_voice_dbfs: float | None = None

        self._ws_send_lock = asyncio.Lock()
        self._commit_lock = asyncio.Lock()
        self._resp_seq: int = 0
        self._item_seq: int = 0
        self._active_resp_id: str | None = None
        self._active_resp_task: asyncio.Task | None = None
        self._speech_gate_clear = asyncio.Event()
        self._speech_gate_clear.set()
        self._active_speech_segments: set[str] = set()
        self._intent_epoch: int = 0
        self._queued_response_create: bool = False
        self._pending_commit_tasks: set[asyncio.Task] = set()
        self._urgent_after_tool: bool = False
        self._stop_confirmed_since_stop: bool = False
        self._incomplete_buf: str = ""
        self._incomplete_flush_task: asyncio.Task | None = None
        self._closed: bool = False

    async def _send(self, payload: Mapping[str, Any]) -> None:
        if self._closed:
            return
        async with self._ws_send_lock:
            if not self._closed:
                await self.ws.send(json.dumps(payload, ensure_ascii=False))

    def _next_resp_id(self) -> str:
        self._resp_seq += 1
        return f"resp_glide_{self._resp_seq:04d}"

    def _next_item_id(self, prefix: str = "item") -> str:
        self._item_seq += 1
        return f"{prefix}_{self._item_seq:04d}"

    async def run(self) -> None:
        try:
            self._vad = self._vad_factory()
            await self._send({"type": "session.created", "session": {"model": self.model_name}})
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                await self._handle_client_event(json.loads(raw))
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as exc:
            log.exception("Session error: %s", exc)
            try:
                await self._send({"type": "error", "error": {"type": "server_error", "message": str(exc)[:300]}})
            except Exception:
                pass
        finally:
            self._closed = True
            if self._incomplete_flush_task and not self._incomplete_flush_task.done():
                self._incomplete_flush_task.cancel()
            await self._cancel_active_response(emit_done=False)
            for t in list(self._pending_commit_tasks):
                t.cancel()
            if self._pending_commit_tasks:
                await asyncio.gather(*self._pending_commit_tasks, return_exceptions=True)

    async def _handle_client_event(self, ev: Mapping[str, Any]) -> None:
        kind = ev.get("type")
        if kind == "session.update":
            await self._on_session_update(ev.get("session") or {})
        elif kind == "conversation.item.create":
            await self._on_item_create(ev)
        elif kind == "conversation.item.delete":
            self._on_item_delete(ev.get("item_id"))
        elif kind == "conversation.item.truncate":
            self._on_item_truncate(ev.get("item_id"), ev.get("audio_end_ms"))
        elif kind == "input_audio_buffer.append":
            audio_b64 = ev.get("audio") or ""
            if audio_b64:
                await self._on_audio_chunk(base64.b64decode(audio_b64))
        elif kind == "response.create":
            await self._on_response_create(ev.get("event_id"))
        elif kind == "response.cancel":
            await self._cancel_active_response(emit_done=True)

    async def _on_session_update(self, session: Mapping[str, Any]) -> None:
        self.instructions = session.get("instructions") or ""
        self.language = detect_language(self.instructions)
        audio_out = (session.get("audio") or {}).get("output") or {}
        if audio_out.get("voice"):
            self.voice = str(audio_out["voice"])
        self.raw_tools = list(session.get("tools") or [])
        self.chat_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description") or "",
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            }
            for t in self.raw_tools
            if t.get("type") == "function" and t.get("name")
        ]
        echo = {
            "model": self.model_name,
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_IN},
                    "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True},
                },
                "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_OUT}, "voice": self.voice},
            },
            "instructions": self.instructions,
            "tools": self.raw_tools,
            "tool_choice": "auto",
        }
        await self._send({"type": "session.updated", "session": echo})

    async def _on_item_create(self, ev: Mapping[str, Any]) -> None:
        item = ev.get("item") or {}
        item_id = item.get("id") or self._next_item_id("ci")
        itype = item.get("type")
        if itype == "message":
            texts = [c.get("text", "") for c in (item.get("content") or []) if isinstance(c, Mapping)]
            text = "".join(texts)
            if self._initial_obs_id is None:
                self._initial_obs_id = item_id
                self._initial_obs_text = text
                self._latest_obs_text = text
            elif text:
                self._history.append({"role": item.get("role", "user"), "content": text})
        elif itype == "function_call_output":
            call_id = item.get("call_id") or ""
            output = item.get("output") or ""
            if call_id in self._completed_call_msgs:
                self._completed_call_msgs[call_id]["content"] = output
            else:
                info = self._open_calls.pop(call_id, None) or {}
                tool_name = info.get("name") or ""
                if info.get("placeholder") is not None:
                    msg = info["placeholder"]
                    msg["content"] = output
                else:
                    msg = {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": output}
                    self._history.append(msg)
                self._completed_call_msgs[call_id] = msg
                if SNAPSHOT_MARKER in output:
                    self._latest_obs_text = output
                ok = not output.lstrip().startswith("### Error") and "Error:" not in output[:80]
                if tool_name == "finish_task":
                    accepted = False
                    try:
                        parsed_out = json.loads(output)
                        if isinstance(parsed_out, dict):
                            accepted = bool(parsed_out.get("accepted"))
                    except (ValueError, TypeError):
                        pass
                    if accepted or "Completion declaration recorded" in output:
                        self._task_finished = True
                elif tool_name:
                    self.ledger.record_action(tool_name, info.get("arguments", "{}"), ok, output)
                    self.memory.add("action", f"{tool_name}({info.get('arguments', '')[:120]}) -> {'ok' if ok else 'err'}")
                    snap_sha = hashlib.sha1(self._latest_obs_text.encode("utf-8", errors="ignore")).hexdigest()[:12]
                    sig = (tool_name, str(info.get("arguments", "")), snap_sha)
                    if sig == self._last_tool_sig:
                        self._repeat_tool_count += 1
                    else:
                        self._last_tool_sig = sig
                        self._repeat_tool_count = 1
                self._unanswered_tool_result = True
        await self._send({"type": "conversation.item.created", "item": {"id": item_id}})

        if self._urgent_after_tool and not self._open_calls and self._gate_is_open() and self._active_resp_id is None:
            self._urgent_after_tool = False
            if self.ledger.stopped:
                self._start_stop_ack_response()
            else:
                self._start_planner_response(
                    reason="urgent_after_tool",
                    priority_speech=bool(self.ledger.pending_question or self.ledger.pending_insert_detour),
                )

    def _on_item_delete(self, item_id: str | None) -> None:
        if not item_id:
            return
        if item_id == self._initial_obs_id:
            self._initial_obs_deleted = True
            return
        rec = self._out_items.pop(item_id, None)
        if rec is not None:
            msg_ref = rec.get("message_ref")
            if msg_ref in self._history:
                self._history.remove(msg_ref)
            if rec.get("text") and rec.get("text") == self._last_spoken:
                self._last_spoken = ""
                self._last_spoken_at = 0.0

    def _on_item_truncate(self, item_id: str | None, audio_end_ms: int | None) -> None:
        if not item_id or item_id not in self._out_items or audio_end_ms is None:
            return
        rec = self._out_items[item_id]
        dur_ms = max(1, rec.get("duration_ms", 1))
        ratio = max(0.0, min(1.0, audio_end_ms / dur_ms))
        full_text = rec.get("text", "")
        cut_text = full_text[: int(round(len(full_text) * ratio))].strip()
        msg = rec.get("message_ref")
        if msg is not None and isinstance(msg.get("content"), str):
            msg["content"] = cut_text

    async def _on_response_create(self, event_id: str | None) -> None:
        if self._active_resp_id is not None:
            self._queued_response_create = True
            return
        if self.ledger.stopped:
            self._start_stop_ack_response()
            return
        if not self._gate_is_open():
            self._unanswered_tool_result = True
            return
        if self._task_finished or self._open_calls:
            return
        self._start_planner_response(
            reason="client_request",
            priority_speech=bool(self.ledger.pending_question or self.ledger.pending_insert_detour),
        )

    def _gate_is_open(self) -> bool:
        return self._speech_gate_clear.is_set() and not self._vad_speaking and not self._active_speech_segments

    def _sync_speech_gate(self) -> None:
        if not self._vad_speaking and not self._active_speech_segments:
            self._speech_gate_clear.set()
        else:
            self._speech_gate_clear.clear()

    def _recent_spoken(self) -> str:
        if self._last_spoken and (time.monotonic() - self._last_spoken_at) <= 5.0:
            return self._last_spoken
        return ""

    # ------------------------------------------------------------------ streaming audio + VAD + Semantic EOU
    async def _on_audio_chunk(self, pcm_24k: bytes) -> None:
        import numpy as np

        samples_16k = resample_24k_to_16k(pcm_24k)
        if samples_16k.size == 0:
            return
        self._audio_16k_buf = (
            samples_16k if self._audio_16k_buf is None else np.concatenate([self._audio_16k_buf, samples_16k])
        )
        # Keep bounded rolling audio window (<= 45s) while preserving any active speech segment + prefix pad.
        max_ring = 45 * SAMPLE_RATE_VAD
        if self._audio_16k_buf.size > max_ring:
            keep_from = self._audio_base_16k + (self._audio_16k_buf.size - max_ring)
            if self._vad_run_start_16k is not None:
                keep_from = min(keep_from, max(0, self._vad_run_start_16k - int((PREFIX_PAD_S + 0.5) * SAMPLE_RATE_VAD)))
            drop = keep_from - self._audio_base_16k
            if drop > 0:
                self._audio_16k_buf = self._audio_16k_buf[drop:]
                self._audio_base_16k += drop
        self._vad_buf = samples_16k if self._vad_buf is None else np.concatenate([self._vad_buf, samples_16k])

        min_speech_samples = int(MIN_SPEECH_S * SAMPLE_RATE_VAD)
        is_opening = self._vad_turn_index == 0 and not self._first_task_action_sent
        base_silence_s = OPENING_BASE_SILENCE_S if is_opening else MIDTASK_SILENCE_S
        base_silence_samples = int(base_silence_s * SAMPLE_RATE_VAD)
        hold_silence_samples = int((OPENING_PAUSE_HOLD_S if is_opening else MIDTASK_PAUSE_HOLD_S) * SAMPLE_RATE_VAD)

        while self._vad_buf.size >= VAD_WINDOW:
            frame = self._vad_buf[:VAD_WINDOW]
            self._vad_buf = self._vad_buf[VAD_WINDOW:]
            prob = float(self._vad(frame))
            frame_db = rms_dbfs(frame)
            speech = prob >= 0.50 or (self._vad_speaking and prob >= 0.35)

            if not self._vad_speaking:
                if speech:
                    if self._vad_run_samples == 0:
                        self._vad_run_start_16k = self._vad_pos_16k
                        self._vad_seg_dbfs = []
                    self._vad_run_samples += VAD_WINDOW
                    if prob >= 0.50:
                        self._vad_seg_dbfs.append(frame_db)
                    if self._vad_run_samples >= min_speech_samples:
                        self._vad_speaking = True
                        self._vad_silence_samples = 0
                        self._vad_last_voice_16k = self._vad_pos_16k + VAD_WINDOW
                        self._vad_pause_checked = False
                        self._vad_pause_hold = False
                        self._vad_emitted_start = False
                        self._vad_item_id = self._next_item_id("usr")
                        await self._maybe_emit_speech_started()
                else:
                    self._vad_run_samples = 0
                    self._vad_seg_dbfs = []
            else:
                if speech:
                    if prob >= 0.50:
                        self._vad_seg_dbfs.append(frame_db)
                        if is_opening and len(self._vad_seg_dbfs) >= 8:
                            self._ref_voice_dbfs = percentile(self._vad_seg_dbfs, 0.75)
                    self._vad_silence_samples = 0
                    self._vad_last_voice_16k = self._vad_pos_16k + VAD_WINDOW
                    self._vad_pause_checked = False
                    self._vad_pause_hold = False
                    if not self._vad_emitted_start:
                        await self._maybe_emit_speech_started()
                else:
                    self._vad_silence_samples += VAD_WINDOW
                    if not self._vad_pause_checked and self._vad_silence_samples >= base_silence_samples:
                        self._vad_pause_checked = True
                        await self._check_pause_hold(is_opening=is_opening)
                    target_silence = hold_silence_samples if self._vad_pause_hold else base_silence_samples
                    if self._vad_silence_samples >= target_silence:
                        await self._finalize_vad_segment()

            self._vad_pos_16k += VAD_WINDOW

    async def _maybe_emit_speech_started(self) -> None:
        if self._vad_emitted_start or self._vad_run_start_16k is None:
            return
        seg_db = percentile(self._vad_seg_dbfs, 0.85) if self._vad_seg_dbfs else -40.0
        if self._ref_voice_dbfs is not None and (seg_db - self._ref_voice_dbfs) < BACKGROUND_SUPPRESS_REL_DB:
            return
        self._vad_emitted_start = True
        if self._vad_item_id:
            self._active_speech_segments.add(self._vad_item_id)
        if self._incomplete_flush_task and not self._incomplete_flush_task.done():
            self._incomplete_flush_task.cancel()
            self._incomplete_flush_task = None
        self._sync_speech_gate()
        start_ms = self._vad_run_start_16k * 1000 // SAMPLE_RATE_VAD
        await self._send({
            "type": "input_audio_buffer.speech_started",
            "item_id": self._vad_item_id,
            "audio_start_ms": start_ms,
        })

    def _slice_audio_16k(self, start_16k: int, end_16k: int) -> Any:
        import numpy as np

        if self._audio_16k_buf is None or self._audio_16k_buf.size == 0:
            return np.zeros(0, dtype=np.float32)
        lo = max(0, start_16k - int(PREFIX_PAD_S * SAMPLE_RATE_VAD) - self._audio_base_16k)
        hi = min(self._audio_16k_buf.size, max(0, end_16k + int(0.15 * SAMPLE_RATE_VAD) - self._audio_base_16k))
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self._audio_16k_buf[lo:hi].copy()

    def _asr_hints(self) -> str:
        extra = " ".join(self.ledger.opening_instructions[-2:])
        return extract_page_hints(self._latest_obs_text, extra_context=extra)

    async def _check_pause_hold(self, *, is_opening: bool) -> None:
        """Semantic End-of-Utterance check at pause onset using SemanticGate (zero regex).

        On mid-task pauses, performs a single `classify_turn` call (which returns BOTH
        intent AND `complete`) and caches the verdict so finalizing the segment needs
        ZERO second LLM roundtrip (~550 ms faster mid-task resume & STOP response).
        """
        if self._vad_run_start_16k is None or self._vad_last_voice_16k is None:
            return
        if not self._vad_emitted_start:
            return
        audio = self._slice_audio_16k(self._vad_run_start_16k, self._vad_last_voice_16k)
        hints = self._asr_hints()
        try:
            partial = (await self.asr.transcribe(audio, language=self.language, initial_prompt=hints)).strip()
        except Exception:
            self._vad_cached_partial = None
            return
        if not partial:
            self._vad_cached_partial = (self._vad_run_start_16k, self._vad_last_voice_16k, partial, None)
            return
        if is_opening:
            self._vad_cached_partial = (self._vad_run_start_16k, self._vad_last_voice_16k, partial, None)
            complete = await self.semantic_gate.check_eou(partial, is_opening=True)
            if not complete:
                self._vad_pause_hold = True
                log.info("Semantic EOU holding VAD open across opening pause (partial=%r)", partial)
            return
        # Mid-task: single combined classify_turn call gives both completeness AND intent!
        seg_dbfs = percentile(self._vad_seg_dbfs, 0.75) if self._vad_seg_dbfs else -60.0
        rel_db = (seg_dbfs - self._ref_voice_dbfs) if self._ref_voice_dbfs is not None else 0.0
        full_text = (self._incomplete_buf + " " + partial).strip() if self._incomplete_buf else partial
        verdict = await self.semantic_gate.classify_turn(
            full_text,
            active_task=" | ".join(self.ledger.opening_instructions),
            last_spoken=self._recent_spoken(),
            acoustic_rel_db=rel_db,
            page_title=_extract_page_title(self._latest_obs_text)[:80],
            ledger_context=self.ledger.format_for_gate(),
        )
        self._vad_cached_partial = (self._vad_run_start_16k, self._vad_last_voice_16k, partial, verdict)
        if not verdict.complete and verdict.intent != "STOP" and not verdict.uncertain:
            self._vad_pause_hold = True
            log.info("Semantic EOU holding VAD open across mid-task pause (partial=%r intent=%s)", partial, verdict.intent)

    async def _finalize_vad_segment(self) -> None:
        start_16k = self._vad_run_start_16k or 0
        end_16k = self._vad_last_voice_16k or self._vad_pos_16k
        item_id = self._vad_item_id or self._next_item_id("usr")
        emitted_start = self._vad_emitted_start
        seg_dbfs = percentile(self._vad_seg_dbfs, 0.75) if self._vad_seg_dbfs else -60.0
        turn_index = self._vad_turn_index

        self._vad_speaking = False
        self._vad_run_samples = 0
        self._vad_silence_samples = 0
        self._vad_run_start_16k = None
        self._vad_last_voice_16k = None
        self._vad_seg_dbfs = []
        self._vad_emitted_start = False
        self._vad_item_id = None
        self._vad_pause_checked = False
        self._vad_pause_hold = False

        if turn_index == 0 and self._ref_voice_dbfs is None and seg_dbfs > -55.0:
            self._ref_voice_dbfs = seg_dbfs
        rel_db = (seg_dbfs - self._ref_voice_dbfs) if self._ref_voice_dbfs is not None else 0.0
        audio = self._slice_audio_16k(start_16k, end_16k)
        end_ms = max(start_16k * 1000 // SAMPLE_RATE_VAD + 1, end_16k * 1000 // SAMPLE_RATE_VAD)

        if emitted_start:
            await self._send({
                "type": "input_audio_buffer.speech_stopped",
                "item_id": item_id,
                "audio_end_ms": end_ms,
            })

        cached = self._vad_cached_partial
        self._vad_cached_partial = None
        same_slice = cached is not None and cached[0] == start_16k and cached[1] == end_16k
        cached_text = cached[2] if same_slice else None
        cached_verdict = cached[3] if same_slice else None

        task = asyncio.create_task(
            self._process_user_segment(
                item_id=item_id,
                audio_16k=audio,
                rel_db=rel_db,
                turn_index=turn_index,
                emitted_start=emitted_start,
                start_ms=start_16k * 1000 // SAMPLE_RATE_VAD,
                end_ms=end_ms,
                cached_text=cached_text,
                cached_verdict=cached_verdict,
            )
        )
        self._pending_commit_tasks.add(task)
        task.add_done_callback(self._pending_commit_tasks.discard)

    # ------------------------------------------------------------------ ASR + SemanticGate
    async def _process_user_segment(self, **kwargs: Any) -> None:
        item_id = str(kwargs.get("item_id") or "")
        try:
            async with self._commit_lock:
                await self._process_user_segment_locked(**kwargs)
        except asyncio.CancelledError:
            if item_id:
                self._active_speech_segments.discard(item_id)
            self._sync_speech_gate()
            raise
        except Exception as exc:
            log.exception("Error processing user segment %s: %s", item_id, exc)
            self._release_gate_and_maybe_resume(item_id=item_id, emitted_start=bool(kwargs.get("emitted_start", True)))

    async def _process_user_segment_locked(
        self,
        *,
        item_id: str,
        audio_16k: Any,
        rel_db: float,
        turn_index: int,
        emitted_start: bool,
        start_ms: int,
        end_ms: int,
        cached_text: str | None = None,
        cached_verdict: Any = None,
    ) -> None:
        if not emitted_start and rel_db < BACKGROUND_SUPPRESS_REL_DB:
            self._active_speech_segments.discard(item_id)
            self._sync_speech_gate()
            log.info("Dropped acoustically suppressed background segment (rel_db=%.1f)", rel_db)
            return

        if cached_text is not None:
            text = cached_text.strip()
        else:
            hints = self._asr_hints()
            text = (await self.asr.transcribe(audio_16k, language=self.language, initial_prompt=hints)).strip()
        log.info("ASR [%s] turn=%d rel_db=%.1f emitted=%s text=%r", item_id, turn_index, rel_db, emitted_start, text)

        if not text:
            self._release_gate_and_maybe_resume(item_id=item_id, emitted_start=emitted_start)
            return

        recent_spoken = self._recent_spoken()
        if recent_spoken and is_echo(text, recent_spoken):
            log.info("Ignored self-echo: %r", text)
            self._release_gate_and_maybe_resume(item_id=item_id, emitted_start=emitted_start)
            return

        if self._vad_turn_index == 0 and not self._first_task_action_sent and rel_db > BACKGROUND_CLASSIFY_REL_DB:
            self._vad_turn_index += 1
            self._intent_epoch += 1
            self.ledger.add_opening(text)
            self.memory.add("speech", f"[OPENING] {text}")
            self._insert_placeholders()
            self._history.append({"role": "user", "content": text})
            self._active_speech_segments.discard(item_id)
            self._sync_speech_gate()
            if self._gate_is_open() and self._active_resp_id is None and not self._open_calls:
                self._start_planner_response(reason="opening")
            return

        if self._incomplete_buf:
            text = (self._incomplete_buf + " " + text).strip()
            self._incomplete_buf = ""
        if self._incomplete_flush_task and not self._incomplete_flush_task.done():
            self._incomplete_flush_task.cancel()
            self._incomplete_flush_task = None

        if cached_verdict is not None:
            verdict = cached_verdict
        else:
            verdict = await self.semantic_gate.classify_turn(
                text,
                active_task=" | ".join(self.ledger.opening_instructions),
                last_spoken=recent_spoken,
                acoustic_rel_db=rel_db,
                page_title=_extract_page_title(self._latest_obs_text)[:80],
                ledger_context=self.ledger.format_for_gate(),
            )
        # If classification failed/truncated (UNCERTAIN), retry once cleanly; if still uncertain,
        # NEVER fabricate a fake STOP command or tell the user they asked to stop — instead keep
        # execution safely paused and ask for brief clarification.
        if verdict.uncertain or verdict.intent == "UNCERTAIN":
            log.warning("SemanticGate [%s] returned UNCERTAIN; retrying once", item_id)
            verdict = await self.semantic_gate.classify_turn(
                text,
                active_task=" | ".join(self.ledger.opening_instructions),
                last_spoken=recent_spoken,
                acoustic_rel_db=rel_db,
                page_title=_extract_page_title(self._latest_obs_text)[:80],
                ledger_context=self.ledger.format_for_gate(),
            )
        intent = verdict.intent
        addressed = verdict.addressed
        log.info(
            "SemanticGate [%s] intent=%s addressed=%s complete=%s uncertain=%s summary=%r",
            item_id, intent, addressed, verdict.complete, verdict.uncertain, verdict.summary,
        )

        if verdict.uncertain or intent == "UNCERTAIN":
            self.memory.add("memo", f"[UNCERTAIN] {text}")
            await self._cancel_active_response(emit_done=True)
            self._active_speech_segments.discard(item_id)
            self._sync_speech_gate()
            if not self._open_calls and self._active_resp_id is None:
                clarify = "Sorry, I didn't quite catch that — should I stop or keep going?"
                rid = self._next_resp_id()
                self._active_resp_id = rid
                msg = {"role": "assistant", "content": clarify}
                self._history.append(msg)
                await self._send({"type": "response.created", "response": {"id": rid}})
                msg_id = await self._emit_spoken_message(rid, clarify, msg)
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "completed", "output": [{"id": msg_id}], "usage": {}},
                })
            return

        if not addressed or intent in ("SIDE_TALK", "BACKGROUND"):
            self.memory.add("memo", f"[IGNORED {intent} rel_db={rel_db:.1f}] {text}")
            self._release_gate_and_maybe_resume(item_id=item_id, emitted_start=emitted_start)
            return

        if intent == "BACKCHANNEL":
            self.memory.add("speech", f"[BACKCHANNEL] {text}")
            self._release_gate_and_maybe_resume(item_id=item_id, emitted_start=emitted_start)
            return

        # If a non-STOP actionable utterance is still grammatically incomplete after VAD finalized
        # (e.g. a long >1.15s mid-sentence hesitation pause), hold it briefly so the user's
        # continuation merges cleanly instead of dispatching a half-finished change.
        if not verdict.complete and intent != "STOP" and not verdict.uncertain:
            self._incomplete_buf = text
            self._active_speech_segments.discard(item_id)
            self._sync_speech_gate()
            self._incomplete_flush_task = asyncio.create_task(self._flush_incomplete_after(2.2, text))
            log.info("Holding semantically incomplete mid-task fragment for continuation: %r", text)
            return

        self._vad_turn_index += 1
        self._intent_epoch += 1
        self.memory.add("speech", f"[{intent}] {text}")
        self.ledger.add_update(intent, text, verdict.summary, verdict.replaces_old)

        await self._cancel_active_response(emit_done=True)
        self._active_speech_segments.discard(item_id)
        self._sync_speech_gate()

        if intent == "STOP":
            self._stop_confirmed_since_stop = False
            self._insert_placeholders()
            self._history.append({"role": "user", "content": f"[USER SAID STOP]: {text}"})
            if self._open_calls or not self._gate_is_open():
                self._urgent_after_tool = True
            else:
                self._start_stop_ack_response()
            return

        self._insert_placeholders()
        if intent == "QUESTION":
            self._history.append({
                "role": "user",
                "content": (
                    f"[URGENT USER QUESTION]: {text}\n"
                    "(Answer this question aloud concisely & truthfully right now using ONLY observed facts/verified completed actions, "
                    "AND continue executing the task with the next tool call.)"
                ),
            })
        elif intent == "INSERT":
            self._history.append({
                "role": "user",
                "content": (
                    f"[URGENT INSERT DETOUR]: {text}\n"
                    "(CRITICAL ORDERING: Complete and verbally report/answer this detour FIRST before taking ANY further action on the suspended original task. "
                    "If the detour asks a question answerable from the current snapshot, speak the exact answer in your assistant text immediately BEFORE any draft/original-task tool call!)"
                ),
            })
        else:
            self._history.append({"role": "user", "content": f"[MID-TASK USER {intent}]: {text}"})

        if self._open_calls or not self._gate_is_open():
            self._urgent_after_tool = True
        else:
            self._start_planner_response(
                reason=f"midtask_{intent.lower()}",
                priority_speech=(intent in ("QUESTION", "INSERT")),
            )

    async def _flush_incomplete_after(self, delay_s: float, expected_text: str) -> None:
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return
        async with self._commit_lock:
            if self._closed or self._incomplete_buf != expected_text or self._vad_speaking or self._active_speech_segments:
                return
            text = self._incomplete_buf
            self._incomplete_buf = ""
            verdict = await self.semantic_gate.classify_turn(
                text,
                active_task=" | ".join(self.ledger.opening_instructions),
                last_spoken=self._recent_spoken(),
                page_title=_extract_page_title(self._latest_obs_text)[:80],
                ledger_context=self.ledger.format_for_gate(),
            )
            intent = verdict.intent
            if not verdict.addressed or intent in ("SIDE_TALK", "BACKGROUND", "BACKCHANNEL"):
                return
            self._vad_turn_index += 1
            self._intent_epoch += 1
            self.memory.add("speech", f"[{intent}] {text}")
            self.ledger.add_update(intent, text, verdict.summary, verdict.replaces_old)
            await self._cancel_active_response(emit_done=True)
            self._insert_placeholders()
            self._history.append({"role": "user", "content": f"[MID-TASK USER {intent}]: {text}"})
            if self._open_calls or not self._gate_is_open():
                self._urgent_after_tool = True
            else:
                self._start_planner_response(
                    reason=f"midtask_{intent.lower()}",
                    priority_speech=(intent in ("QUESTION", "INSERT")),
                )

    def _release_gate_and_maybe_resume(self, *, item_id: str = "", emitted_start: bool = True) -> None:
        if item_id:
            self._active_speech_segments.discard(item_id)
        self._sync_speech_gate()
        if not self._gate_is_open():
            return
        if self._urgent_after_tool and not self._open_calls and self._active_resp_id is None:
            self._urgent_after_tool = False
            if self.ledger.stopped:
                self._start_stop_ack_response()
            else:
                self._start_planner_response(
                    reason="urgent_after_tool",
                    priority_speech=bool(self.ledger.pending_question or self.ledger.pending_insert_detour),
                )
            return
        if (
            emitted_start
            and self._unanswered_tool_result
            and self._active_resp_id is None
            and not self._open_calls
            and not self.ledger.stopped
            and not self._task_finished
        ):
            self._start_planner_response(
                reason="resume_after_ignored_speech",
                priority_speech=bool(self.ledger.pending_question or self.ledger.pending_insert_detour),
            )

    # ------------------------------------------------------------------ planner responses
    def _insert_placeholders(self) -> None:
        for call_id, info in self._open_calls.items():
            if info.get("placeholder") is None:
                ph = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": info.get("name") or "",
                    "content": "(This function is still running; its result will follow.)",
                }
                info["placeholder"] = ph
                self._history.append(ph)

    def _build_planner_messages(self) -> list[dict[str, Any]]:
        policy = PLANNER_EXECUTION_POLICY
        ledger_txt = self.ledger.format_for_planner(self.language)
        messages: list[dict[str, Any]] = [{"role": "system", "content": f"{self.instructions}\n{policy}\n{ledger_txt}"}]

        has_tool_obs = any(m.get("role") == "tool" and SNAPSHOT_MARKER in (m.get("content") or "") for m in self._history)
        if self._initial_obs_text and not self._initial_obs_deleted and not has_tool_obs:
            messages.append({"role": "user", "content": self._initial_obs_text})

        snap_indices = [
            i for i, m in enumerate(self._history) if m.get("role") == "tool" and SNAPSHOT_MARKER in (m.get("content") or "")
        ]
        fold_set = set(snap_indices[:-1])
        for i, m in enumerate(self._history):
            copy = dict(m)
            if i in fold_set and isinstance(copy.get("content"), str):
                copy["content"] = copy["content"].split(SNAPSHOT_MARKER)[0].rstrip() + "\n" + FOLDED_SNAPSHOT_TEXT
            messages.append(copy)

        if self._repeat_tool_count >= 3:
            messages.append({
                "role": "user",
                "content": "[SYSTEM NOTE]: Recent actions repeated without changing the page. Inspect the snapshot and try a different ref, scroll, or approach.",
            })
        return messages

    async def _cancel_active_response(self, *, emit_done: bool) -> None:
        task = self._active_resp_task
        rid = self._active_resp_id
        self._active_resp_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        if emit_done and rid is not None and self._active_resp_id == rid:
            self._active_resp_id = None
            await self._send({
                "type": "response.done",
                "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
            })

    def _start_stop_ack_response(self) -> None:
        if self._active_resp_id is not None or self._closed:
            return
        self._unanswered_tool_result = False
        rid = self._next_resp_id()
        self._active_resp_id = rid
        self._active_resp_task = asyncio.create_task(self._run_stop_ack(rid))

    async def _run_stop_ack(self, rid: str) -> None:
        try:
            await self._send({"type": "response.created", "response": {"id": rid}})
            if not self._stop_confirmed_since_stop:
                self._stop_confirmed_since_stop = True
                n_ok = self.ledger.total_succeeded_actions
                done_str = (
                    f"I completed {n_ok} step(s) so far"
                    if n_ok
                    else "no changes were submitted yet"
                )
                reply_text = f"Okay, I've stopped right away. {done_str}, and I won't continue further. Let me know what you'd like next."
            else:
                reply_text = "I'm stopped and waiting for your next instruction."

            msg = {"role": "assistant", "content": reply_text}
            self._history.append(msg)
            msg_id = await self._emit_spoken_message(rid, reply_text, msg)
            self._active_resp_id = None
            await self._send({
                "type": "response.done",
                "response": {"id": rid, "status": "completed", "output": [{"id": msg_id}], "usage": {}},
            })
            self._flush_queued_response_create()
        except asyncio.CancelledError:
            if self._active_resp_id == rid:
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                })
            raise

    def _flush_queued_response_create(self) -> None:
        if not self._queued_response_create or self._active_resp_id is not None or self._closed:
            return
        self._queued_response_create = False
        if self.ledger.stopped:
            self._start_stop_ack_response()
        elif self._gate_is_open() and not self._task_finished and not self._open_calls:
            self._start_planner_response(
                reason="queued_client_request",
                priority_speech=bool(self.ledger.pending_question or self.ledger.pending_insert_detour),
            )

    def _can_emit_tools(self, intent_epoch: int) -> bool:
        return (
            not self._closed
            and not self.ledger.stopped
            and self._intent_epoch == intent_epoch
            and self._gate_is_open()
        )

    def _start_planner_response(self, *, reason: str, priority_speech: bool = False) -> None:
        if self._active_resp_id is not None or self._closed:
            return
        self._unanswered_tool_result = False
        rid = self._next_resp_id()
        self._active_resp_id = rid
        self._active_resp_task = asyncio.create_task(self._run_planner(rid, reason=reason, priority_speech=priority_speech))

    async def _run_planner(self, rid: str, *, reason: str, priority_speech: bool = False) -> None:
        intent_epoch = self._intent_epoch
        try:
            await self._send({"type": "response.created", "response": {"id": rid}})
            self._insert_placeholders()
            messages = self._build_planner_messages()
            t0 = time.monotonic()
            ans = await self.planner_llm.complete(messages, tools=self.chat_tools, max_completion_tokens=1024)
            dt = time.monotonic() - t0

            while not self._gate_is_open() and not self.ledger.stopped and self._intent_epoch == intent_epoch:
                await self._speech_gate_clear.wait()

            if not self._can_emit_tools(intent_epoch):
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                })
                return

            content = (ans.get("content") or "").strip()
            calls = list(ans.get("calls") or [])

            # If an INSERT detour is active and the planner returned a tool call with zero spoken text,
            # synthesize the concise spoken detour answer/update FIRST using a clean prose-only prompt
            # (omitting raw tool_call history so models never emit DSML/tool markup in speech).
            if self.ledger.pending_insert_detour and not content and calls:
                detour_msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are a concise voice assistant. Answer the user's urgent side question in ONE plain "
                            "spoken sentence using ONLY facts visible in the page snapshot below. Plain speech only — "
                            "no markdown, no code, no XML/tool tags."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Current page snapshot:\n{self._latest_obs_text[:6000]}\n\n"
                            f"User detour request: {self.ledger.pending_insert_detour}"
                        ),
                    },
                ]
                try:
                    ans_d = await self.planner_llm.complete(detour_msgs, tools=None, max_completion_tokens=160)
                    while not self._gate_is_open() and not self.ledger.stopped and self._intent_epoch == intent_epoch:
                        await self._speech_gate_clear.wait()
                    if not self._can_emit_tools(intent_epoch):
                        self._active_resp_id = None
                        await self._send({
                            "type": "response.done",
                            "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                        })
                        return
                    raw_detour = (ans_d.get("content") or "").strip()
                    if raw_detour and "<\uff5c" not in raw_detour and "DSML" not in raw_detour:
                        content = raw_detour
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.debug("INSERT detour speak-first repair skipped (%s)", exc)

            if not calls and not self.ledger.stopped and not self._task_finished and self.chat_tools:
                repair_msgs = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "[SYSTEM]: Do not pause without acting while the task is incomplete. "
                            "Emit the next tool call right now (or call finish_task if all active requirements are verified complete)."
                        ),
                    },
                ]
                try:
                    ans2 = await self.planner_llm.complete(repair_msgs, tools=self.chat_tools, max_completion_tokens=1024)
                    while not self._gate_is_open() and not self.ledger.stopped and self._intent_epoch == intent_epoch:
                        await self._speech_gate_clear.wait()
                    if not self._can_emit_tools(intent_epoch):
                        self._active_resp_id = None
                        await self._send({
                            "type": "response.done",
                            "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                        })
                        return
                    if ans2.get("calls"):
                        calls = list(ans2["calls"])
                        if ans2.get("content"):
                            content = ans2["content"].strip()
                        ans = ans2
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.debug("Autonomy self-repair skipped (%s)", exc)

            if len(calls) > 1:
                non_finish = [c for c in calls if c["name"] != "finish_task"]
                calls = non_finish[:1] if non_finish else calls[:1]

            log.info("Planner [%s] reason=%s %.2fs text=%r calls=%s", rid, reason, dt, content[:80], [c["name"] for c in calls])

            output_items: list[dict[str, Any]] = []
            must_speak_first = bool(priority_speech or self.ledger.pending_question or self.ledger.pending_insert_detour or not calls)
            should_speak = bool(content) and (
                must_speak_first
                or any(c["name"] == "finish_task" for c in calls)
                or reason.startswith("opening")
                or reason.startswith("midtask_")
            )
            spoken_text = content
            if should_speak and not must_speak_first:
                sents = split_sentences(content)
                first = sents[0] if sents else content
                spoken_text = first if len(first) <= 120 else first[:117].rstrip() + "..."

            # Stage assistant message cleanly: only attach tool_calls once final pre-emission gate passes
            # so cancellation during priority TTS never leaves orphaned tool_calls in history.
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            history_committed = False

            async def emit_calls() -> bool:
                nonlocal history_committed
                while not self._gate_is_open() and not self.ledger.stopped and self._intent_epoch == intent_epoch:
                    await self._speech_gate_clear.wait()
                if not self._can_emit_tools(intent_epoch):
                    return False
                if calls:
                    assistant_msg["tool_calls"] = [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in calls
                    ]
                if not history_committed:
                    self._history.append(assistant_msg)
                    history_committed = True
                for c in calls:
                    if not self._can_emit_tools(intent_epoch):
                        return False
                    fc_item_id = self._next_item_id("fc")
                    self._open_calls[c["id"]] = {"name": c["name"], "arguments": c["arguments"], "placeholder": None}
                    if c["name"] != "finish_task":
                        self._first_task_action_sent = True
                    await self._send({
                        "type": "response.output_item.done",
                        "response_id": rid,
                        "item": {
                            "id": fc_item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": c["id"],
                            "name": c["name"],
                            "arguments": c["arguments"],
                        },
                    })
                    output_items.append({"id": fc_item_id})
                return True

            if must_speak_first:
                if should_speak:
                    if not history_committed:
                        self._history.append(assistant_msg)
                        history_committed = True
                    msg_id = await self._emit_spoken_message(rid, spoken_text, assistant_msg)
                    output_items.append({"id": msg_id})
                    if self.ledger.pending_question:
                        self.ledger.mark_question_answered(spoken_text)
                    if self.ledger.pending_insert_detour:
                        self.ledger.mark_insert_answered(spoken_text)
                if calls:
                    emitted = await emit_calls()
                    if not emitted:
                        self._active_resp_id = None
                        await self._send({
                            "type": "response.done",
                            "response": {"id": rid, "status": "cancelled", "output": output_items, "usage": {}},
                        })
                        return
                elif not history_committed:
                    self._history.append(assistant_msg)
                    history_committed = True
            else:
                emitted = await emit_calls()
                if not emitted:
                    self._active_resp_id = None
                    await self._send({
                        "type": "response.done",
                        "response": {"id": rid, "status": "cancelled", "output": output_items, "usage": {}},
                    })
                    return
                if should_speak:
                    msg_id = await self._emit_spoken_message(rid, spoken_text, assistant_msg)
                    output_items.append({"id": msg_id})

            raw_usage = ans.get("usage") or {}
            usage = {
                "input_token_details": {"text_tokens": raw_usage.get("prompt_tokens", 0)},
                "output_token_details": {"text_tokens": raw_usage.get("completion_tokens", 0)},
            }
            self._active_resp_id = None
            await self._send({
                "type": "response.done",
                "response": {"id": rid, "status": "completed", "output": output_items, "usage": usage},
            })
            self._flush_queued_response_create()
        except asyncio.CancelledError:
            if self._active_resp_id == rid:
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                })
            raise
        except Exception as exc:
            log.exception("Planner response %s failed: %s", rid, exc)
            if self._active_resp_id == rid:
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {
                        "id": rid,
                        "status": "failed",
                        "output": [],
                        "status_details": {"type": "failed", "error": {"type": "server_error", "message": str(exc)[:260]}},
                    },
                })

    async def _emit_spoken_message(self, rid: str, text: str, assistant_msg: dict[str, Any]) -> str:
        msg_id = self._next_item_id("msg")
        pcm = await self.tts.synthesize(text, self.language)
        if pcm:
            self._last_spoken = text
            self._last_spoken_at = time.monotonic()
        dur_ms = int(round((len(pcm) // 2) * 1000 / SAMPLE_RATE_OUT)) if pcm else 0
        self._out_items[msg_id] = {"text": text, "duration_ms": dur_ms, "message_ref": assistant_msg}

        await self._send({"type": "response.output_item.added", "response_id": rid, "item": {"id": msg_id, "type": "message"}})
        chunk_bytes = (SAMPLE_RATE_OUT // 5) * 2
        for off in range(0, len(pcm), chunk_bytes):
            chunk = pcm[off : off + chunk_bytes]
            await self._send({
                "type": "response.output_audio.delta",
                "response_id": rid,
                "item_id": msg_id,
                "delta": base64.b64encode(chunk).decode("ascii"),
            })
        await self._send({"type": "response.output_audio_transcript.delta", "response_id": rid, "item_id": msg_id, "delta": text})
        await self._send({"type": "response.output_audio.done", "response_id": rid, "item_id": msg_id})
        await self._send({
            "type": "response.output_item.done",
            "response_id": rid,
            "item": {
                "id": msg_id,
                "type": "message",
                "status": "completed",
                "content": [{"type": "output_audio", "transcript": text}],
            },
        })
        return msg_id


# ---------------------------------------------------------------------------
# WebSocket Server Entrypoint
# ---------------------------------------------------------------------------

class GlideDuplexServer:
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 28765,
        model_name: str = "glide-synthesis-duplex",
        api_key: str | None = None,
        planner_llm: OpenAIChatClient,
        gate_llm: OpenAIChatClient,
        asr: FasterWhisperASR | Any,
        tts: SpeechSynthesizer | Any,
        vad_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.model_name = model_name
        self.api_key = api_key
        self.planner_llm = planner_llm
        self.gate_llm = gate_llm
        self.asr = asr
        self.tts = tts
        self.vad_factory = vad_factory or SileroVADEngine
        self._server: Any = None

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        parsed = urlsplit(request.path)
        if parsed.path == "/health":
            return Response(200, "OK", Headers([("Content-Type", "application/json")]), b'{"status":"ok"}\n')
        if parsed.path != "/v1/realtime":
            return Response(404, "Not Found", Headers([]), b"Not Found\n")
        if self.api_key:
            if request.headers.get("Authorization", "") != f"Bearer {self.api_key}":
                return Response(401, "Unauthorized", Headers([]), b"Unauthorized\n")
        return None

    async def _handler(self, ws: ServerConnection) -> None:
        qs = parse_qs(urlsplit(ws.request.path).query if ws.request else "")
        req_model = (qs.get("model") or [self.model_name])[0]
        session = GlideDuplexSession(
            ws,
            model_name=req_model,
            planner_llm=self.planner_llm,
            gate_llm=self.gate_llm,
            asr=self.asr,
            tts=self.tts,
            vad_factory=self.vad_factory,
        )
        await session.run()

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            self.host,
            self.port,
            process_request=self._process_request,
            max_size=16 * 1024 * 1024,
            ping_interval=30,
            ping_timeout=30,
        )
        log.info("Glide Synthesis Duplex Server listening on ws://%s:%d/v1/realtime", self.host, self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        await self.planner_llm.close()
        if self.gate_llm is not self.planner_llm:
            await self.gate_llm.close()

    async def serve_forever(self) -> None:
        await self.start()
        try:
            await asyncio.Future()
        finally:
            await self.stop()


def load_glide_conf(conf_path: str | Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    keys: dict[str, str] = {}
    providers: dict[str, dict[str, str]] = {}
    cur = None
    for line in Path(conf_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            cur = s[1:-1].strip()
            continue
        if "=" in s:
            k, v = [x.strip() for x in s.split("=", 1)]
            val = v.strip('"').strip("'")
            if cur == "keys":
                keys[k] = val
            elif cur and cur.startswith("providers."):
                providers.setdefault(cur.split(".", 1)[1], {})[k] = val
    return keys, providers


def _make_endpoint(
    provider_name: str,
    model: str,
    keys: Mapping[str, str],
    providers: Mapping[str, Mapping[str, str]],
    extra: Mapping[str, Any] | None = None,
) -> ModelEndpoint:
    p = providers[provider_name]
    kref = p["key"]
    key = keys.get(kref, kref)
    return ModelEndpoint(base_url=p["base_url"], api_key=key, model=model, extra=extra or {})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Glide Synthesis Full-Duplex Realtime Server")
    parser.add_argument("--backend", default="cascaded", choices=("cascaded", "minicpm"), help="cascaded or native single-model minicpm")
    parser.add_argument("--conf", default="", help="Path to glide.conf with provider credentials")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28765)
    parser.add_argument("--model-name", default="glide-v3-minicpm-duplex")
    parser.add_argument("--api-key-env", default="DUPLEXCUA_MODEL_API_KEY")
    parser.add_argument("--minicpm-url", default="wss://14.17.59.249:18455/v1/realtime")
    parser.add_argument("--minicpm-model", default="minicpm-o5-5-realtime")
    parser.add_argument("--minicpm-key-env", default="MINICPMO_API_KEY")
    parser.add_argument("--minicpm-key-file", default="")
    parser.add_argument("--minicpm-cert", default="")
    parser.add_argument("--minicpm-lang", default="en", choices=("en", "zh"))
    parser.add_argument("--minicpm-slices", type=int, default=1)
    parser.add_argument("--no-audio", action="store_true", help="Disable MiniCPM TTS output audio generation")
    parser.add_argument("--planner-provider", default="local_nj")
    parser.add_argument("--planner-model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--planner-reasoning", default="low")
    parser.add_argument("--fallback-provider", default="local_nj")
    parser.add_argument("--fallback-model", default="aliyun/deepseek-v4.1-flash-1214")
    parser.add_argument("--gate-provider", default="local_nj")
    parser.add_argument("--gate-model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--asr-model", default="large-v3-turbo")
    parser.add_argument("--asr-device", default="cuda")
    parser.add_argument("--asr-compute", default="float16")
    parser.add_argument("--tts-mode", default="edge", choices=("edge", "fallback"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.backend == "minicpm":
        from . import config as glide_config
        from .minicpm_duplex_bridge import MiniCPMDuplexBridgeSession

        mc_key = os.environ.get(args.minicpm_key_env, "").strip()
        if not mc_key and args.minicpm_key_file:
            kf = Path(args.minicpm_key_file).expanduser()
            if kf.is_file():
                mc_key = kf.read_text(encoding="utf-8").strip()
        kmap: dict[str, str] = {}
        pmap: dict[str, dict[str, str]] = {}
        if args.conf and Path(args.conf).is_file():
            kmap, pmap = load_glide_conf(args.conf)
            if not mc_key:
                mc_key = kmap.get(args.minicpm_key_env, "").strip()
        if not mc_key:
            mc_key = glide_config.secret(args.minicpm_key_env) or ""
        if not mc_key:
            raise SystemExit(f"Missing MiniCPM API key ({args.minicpm_key_env})")
        bridge_api_key = os.environ.get(args.api_key_env)

        # Optional System 2 DeepSeek V4.1 Flash planner (when an OpenAI-compatible provider is in --conf)
        s2_planner: OpenAIChatClient | None = None
        llm_providers = {k: v for k, v in pmap.items() if k != "minicpm" and v.get("base_url", "").startswith("http")}
        if llm_providers and args.planner_model:
            p_prov = args.planner_provider if args.planner_provider in llm_providers else ("openai" if "openai" in llm_providers else next(iter(llm_providers)))
            p_extra = {"reasoning_effort": args.planner_reasoning} if args.planner_reasoning else {}
            s2_primary = _make_endpoint(p_prov, args.planner_model, kmap, llm_providers, p_extra)
            s2_planner = OpenAIChatClient(s2_primary)
            log.info("Glide v3 Dual-System S2 enabled: %s @ %s", args.planner_model, s2_primary.base_url)

        async def _serve_minicpm() -> None:
            async def _proc_req(conn: ServerConnection, req: Request) -> Response | None:
                parsed = urlsplit(req.path)
                if parsed.path == "/health":
                    return Response(200, "OK", Headers([("Content-Type", "application/json")]), b'{"status":"ok"}\n')
                if parsed.path != "/v1/realtime":
                    return Response(404, "Not Found", Headers([]), b"Not Found\n")
                if bridge_api_key:
                    auth = req.headers.get("Authorization", "")
                    if auth != f"Bearer {bridge_api_key}":
                        return Response(401, "Unauthorized", Headers(), b"Unauthorized\n")
                return None

            async def _handle(ws: ServerConnection) -> None:
                sess = MiniCPMDuplexBridgeSession(
                    ws,
                    exposed_model=args.model_name,
                    minicpm_url=args.minicpm_url,
                    minicpm_model=args.minicpm_model,
                    api_key=mc_key,
                    ca_cert=args.minicpm_cert or None,
                    lang=args.minicpm_lang,
                    generate_audio=not args.no_audio,
                    slices=args.minicpm_slices,
                    planner_llm=s2_planner,
                )
                await sess.run()

            srv = await serve(
                _handle,
                args.host,
                args.port,
                process_request=_proc_req,
                max_size=16 * 1024 * 1024,
                ping_interval=30,
                ping_timeout=30,
            )
            log.info(
                "Glide v3 Native MiniCPM Duplex Bridge listening on ws://%s:%d/v1/realtime -> %s (%s, s2=%s)",
                args.host,
                args.port,
                args.minicpm_url,
                args.minicpm_model,
                args.planner_model if s2_planner else "off",
            )
            try:
                await asyncio.Future()
            finally:
                srv.close()
                await srv.wait_closed()
                if s2_planner is not None:
                    await s2_planner.close()

        asyncio.run(_serve_minicpm())
        return

    if not args.conf:
        raise SystemExit("--conf is required when --backend=cascaded")
    keys, providers = load_glide_conf(args.conf)
    planner_prov = args.planner_provider if args.planner_provider in providers else ("openai" if "openai" in providers else next(iter(providers)))
    fallback_prov = args.fallback_provider if args.fallback_provider in providers else planner_prov
    gate_prov = args.gate_provider if args.gate_provider in providers else planner_prov
    planner_extra = {"reasoning_effort": args.planner_reasoning} if args.planner_reasoning else {}
    primary = _make_endpoint(planner_prov, args.planner_model, keys, providers, planner_extra)
    fallback = (
        _make_endpoint(fallback_prov, args.fallback_model, keys, providers, planner_extra)
        if args.fallback_model and args.fallback_model != args.planner_model
        else None
    )
    gate_ep = _make_endpoint(gate_prov, args.gate_model, keys, providers, {"reasoning_effort": "none"})

    planner_llm = OpenAIChatClient(primary, fallback)
    gate_llm = OpenAIChatClient(gate_ep)
    asr = FasterWhisperASR(args.asr_model, device=args.asr_device, compute_type=args.asr_compute)
    tts = SpeechSynthesizer(mode=args.tts_mode)
    api_key = os.environ.get(args.api_key_env)

    server = GlideDuplexServer(
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        api_key=api_key,
        planner_llm=planner_llm,
        gate_llm=gate_llm,
        asr=asr,
        tts=tts,
    )
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
