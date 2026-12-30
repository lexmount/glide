"""Glide Synthesis Full-Duplex Realtime Server (OpenAI Realtime WS compatible).

Implements a production full-duplex voice-to-computer-use server speaking the
OpenAI Realtime WebSocket wire protocol (`/v1/realtime`), enabling unmodified
clients — including DuplexCUA-Bench Web & macOS suites and native voice apps —
to connect directly to Glide Synthesis's multi-tier engine:

1. Streaming 24 kHz PCM16 audio intake -> exact 3:2 decimation -> Silero VAD
   with calibrated foreground acoustic level tracking (`ref_voice_dbfs`) so
   low-level background voices (-10 dB) never falsely barge in.
2. Smart semantic endpointing (`looks_incomplete_clause`) that holds opening
   utterances across 1.5–2.5 s mid-sentence hesitation pauses while keeping
   mid-task interjections fast (~0.48 s silence).
3. Local GPU ASR (Faster-Whisper `large-v3-turbo`) with dynamic page-context
   biasing (`initial_prompt` extracted from the active accessibility tree).
4. Two-stage selective interruption gate (`glide_brain.interruption` + sub-second
   fast LLM intent classifier) separating STOP, CORRECTION, APPEND, UNDO, SWITCH,
   INSERT, QUESTION, BACKCHANNEL, SIDE_TALK, and BACKGROUND.
5. Speculative in-flight response gating: while the user is speaking mid-task,
   planner reasoning may continue in the background but tool dispatch is gated
   until intent classification completes — zero wasted latency on side-talk and
   zero accidental actions after STOP.
6. Explicit Active-Requirement Ledger + episodic `HistoryStore` so mid-task
   revisions never drop unchanged original requirements and progress questions
   are answered truthfully from verified screen state.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

import httpx
import websockets
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from .interruption import classify_utterance, is_echo, looks_incomplete_clause
from .memory import HistoryStore

log = logging.getLogger("glide_brain.duplex_server")

SAMPLE_RATE_IN = 24000
SAMPLE_RATE_VAD = 16000
SAMPLE_RATE_OUT = 24000
VAD_WINDOW = 512  # 32 ms at 16 kHz

# Acoustic gating thresholds (dB relative to calibrated foreground voice)
BACKGROUND_SUPPRESS_REL_DB = -8.5
BACKGROUND_CLASSIFY_REL_DB = -8.0

# Endpointing timings
OPENING_BASE_SILENCE_S = 1.45
OPENING_PAUSE_HOLD_S = 3.20
MIDTASK_SILENCE_S = 0.58
MIDTASK_PAUSE_HOLD_S = 1.15
MIN_SPEECH_S = 0.128
PREFIX_PAD_S = 0.45

# Snapshot folding marker (standard Playwright/AX accessibility tree)
SNAPSHOT_MARKER = "### Snapshot"
FOLDED_SNAPSHOT_TEXT = "[snapshot of an earlier turn omitted]"
TERMINATE_TOOLS = frozenset({"terminate", "finish_task"})
MAX_RECENT_SNAPSHOT_CHARS = 60000


# ---------------------------------------------------------------------------
# Pure-numpy / pure-Python audio utilities (zero scipy dependency)
# ---------------------------------------------------------------------------

def pcm16_to_float32(pcm: bytes) -> list[float] | Any:
    """Convert little-endian PCM16 mono bytes to normalized float32 [-1, 1]."""
    try:
        import numpy as np
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    except ImportError:
        import array
        arr = array.array("h")
        arr.frombytes(pcm)
        return [x / 32768.0 for x in arr]


def resample_24k_to_16k(pcm_24k: bytes) -> Any:
    """Exact 3:2 anti-aliased decimation from 24 kHz PCM16 to 16 kHz float32."""
    import numpy as np

    x = np.frombuffer(pcm_24k, dtype="<i2").astype(np.float32) / 32768.0
    n = x.size
    if n < 3:
        return np.zeros(0, dtype=np.float32)
    # Lightweight 3-tap low-pass [0.25, 0.5, 0.25] before 3:2 linear resampling
    if n >= 3:
        y = np.empty_like(x)
        y[0] = x[0]
        y[-1] = x[-1]
        y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
    else:
        y = x
    n_out = (n * 2) // 3
    idx = np.arange(n_out, dtype=np.float32) * 1.5
    return np.interp(idx, np.arange(n, dtype=np.float32), y).astype(np.float32)


def rms_dbfs(samples: Any) -> float:
    """RMS energy in dBFS for float32 samples in [-1, 1]."""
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


def resample_24k_to_16k_fft(pcm_24k: bytes | bytearray | memoryview) -> Any:
    """Exact band-limited FFT resampling from contiguous 24 kHz PCM16 to 16 kHz float32.

    Preserves crisp high-frequency consonants up to the 8 kHz Nyquist limit with zero
    chunk-boundary discontinuities (unlike per-chunk 3-tap filtering).
    """
    import numpy as np

    buf = bytes(pcm_24k)
    n_bytes = len(buf) - (len(buf) % 2)
    if n_bytes < 12:
        return np.zeros(0, dtype=np.float32)
    x = np.frombuffer(buf[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0
    n3 = x.size - (x.size % 3)
    if n3 < 6:
        return np.zeros(0, dtype=np.float32)
    x = x[:n3]
    n_out = (n3 * 2) // 3
    X = np.fft.rfft(x)
    Y = X[: n_out // 2 + 1]
    y = np.fft.irfft(Y, n=n_out) * (n_out / n3)
    return y.astype(np.float32)


_ICON_PUA_RE = re.compile(r"[\ue000-\uf8ff\ufffd]+")
_NOISY_UI_HINT_RE = re.compile(
    r"^(?:skip to |hide |show |toggle |open sidebar|close |product switch|search\b|new chat\b|"
    r"settings\b|help\b|menu\b|navigation\b|fullscreen\b|theater mode\b|mute\b|pause\b|play\b)",
    re.I,
)


def extract_page_hints(observation: str, extra_context: str = "", max_chars: int = 240) -> str:
    """Extract clean proper nouns, emails, repo slugs, and filenames for ASR biasing.

    Strips icon font Private Use Area glyphs and generic UI chrome labels so ASR
    decoders are never polluted with symbol tokens or boilerplate.
    """
    hints: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        t = _ICON_PUA_RE.sub("", tok or "").strip(" ,.;:-–—|•·/\\")
        if not t or len(t) < 3 or len(t) > 48:
            return
        if _NOISY_UI_HINT_RE.match(t):
            return
        if re.fullmatch(r"[0-9:/._-]+", t):
            return
        k = t.lower()
        if k in seen:
            return
        seen.add(k)
        hints.append(t)

    if extra_context:
        for pat in (
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            r"\b[A-Za-z0-9_-]+\.[a-z]{2,4}\b",
            r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b",
        ):
            for m in re.finditer(pat, extra_context):
                add(m.group(0))
                if len(hints) >= 10:
                    break

    if observation:
        for m in re.finditer(r"^- Page Title:\s*(.+)$", observation, re.M):
            title = re.sub(r"^\(\d+\)\s*", "", m.group(1)).strip()
            add(title[:48])
        for m in re.finditer(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", observation):
            add(m.group(0))
            if len(hints) >= 18:
                break
        for m in re.finditer(r"\b[A-Za-z0-9_-]+\.(?:pdf|xlsx|xls|csv|md|txt|py|rs|js|ts|json|yaml|yml|docx|png|jpg)\b", observation, re.I):
            add(m.group(0))
            if len(hints) >= 22:
                break
        for m in re.finditer(r"\b[A-Z]{2,6}[-_][0-9A-Z]{2,10}\b", observation):
            add(m.group(0))
            if len(hints) >= 26:
                break
        for m in re.finditer(r'(?:heading|link)\s+"([A-Z][^"]{2,36})"', observation):
            add(m.group(1))
            if len(hints) >= 28:
                break
    out = ", ".join(hints)
    return out[:max_chars]


def detect_language(instructions: str) -> str:
    """Infer primary language ('zh' or 'en') from session system instructions."""
    if not instructions:
        return "en"
    cjk = len(re.findall(r"[\u4e00-\u9fff]", instructions))
    return "zh" if cjk >= 12 else "en"


# ---------------------------------------------------------------------------
# Pluggable VAD, ASR, TTS, and LLM clients
# ---------------------------------------------------------------------------

class SileroVADEngine:
    """Stateful ONNX Silero VAD on 16 kHz 512-sample frames."""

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
        self._context = x[0, -self.CONTEXT:]
        return float(out[0, 0])


class FasterWhisperASR:
    """Shared thread-safe GPU Faster-Whisper ASR engine."""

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
        # Use beam_size=5 + timestamps enabled so clips >30s seek cleanly across Whisper's 30s
        # encoder window without dropping trailing clauses; keep condition_on_previous_text=False
        # and mild repetition_penalty=1.05 to prevent token-stutter loops on long utterances.
        kwargs: dict[str, Any] = {
            "language": language if language in ("en", "zh") else None,
            "beam_size": 5,
            "best_of": 1,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "repetition_penalty": 1.05,
            "no_repeat_ngram_size": 3,
            "vad_filter": False,
            "without_timestamps": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        segments, _ = self._model.transcribe(arr, **kwargs)
        text = " ".join((seg.text or "").strip() for seg in segments).strip()
        # Filter common Whisper silence hallucinations
        low = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())
        if low in ("thankyou", "thanksforwatching", "you", "bye", "subtitlesby", "谢谢观看", "请不吝点赞"):
            return ""
        return text


class Qwen3ASR:
    """Thread-safe local GPU Qwen3-ASR engine (high accuracy across accents, EN & ZH)."""

    def __init__(self, model_path: str = "Qwen/Qwen3-ASR-1.7B", device: str = "cuda:0") -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        t0 = time.monotonic()
        self._model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device,
            max_inference_batch_size=8,
            max_new_tokens=512,
        )
        self._lock = asyncio.Lock()
        log.info("Loaded Qwen3-ASR (%s) on %s in %.2fs", model_path, device, time.monotonic() - t0)

    async def transcribe(self, audio_16k: Any, *, language: str = "en", initial_prompt: str = "") -> str:
        async with self._lock:
            return await asyncio.to_thread(self._transcribe_sync, audio_16k, language, initial_prompt)

    def _transcribe_sync(self, audio_16k: Any, language: str, initial_prompt: str) -> str:
        import numpy as np

        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.size < int(0.10 * SAMPLE_RATE_VAD):
            return ""
        lang_name = "Chinese" if language == "zh" else ("English" if language == "en" else None)
        kwargs: dict[str, Any] = {"audio": (arr, SAMPLE_RATE_VAD), "language": lang_name}
        if initial_prompt:
            kwargs["context"] = initial_prompt
        try:
            res = self._model.transcribe(**kwargs)
        except TypeError:
            kwargs.pop("context", None)
            res = self._model.transcribe(**kwargs)
        text = (res[0].text if res else "").strip()
        low = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())
        if low in ("thankyou", "thanksforwatching", "you", "bye", "谢谢观看"):
            return ""
        return text


class ParakeetASR:
    """Thread-safe local ONNX NVIDIA Parakeet-TDT ASR engine (ultra-fast, low English WER)."""

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v2") -> None:
        import onnx_asr

        t0 = time.monotonic()
        self._model = onnx_asr.load_model(model_name)
        self._lock = asyncio.Lock()
        log.info("Loaded Parakeet ONNX ASR (%s) in %.2fs", model_name, time.monotonic() - t0)

    async def transcribe(self, audio_16k: Any, *, language: str = "en", initial_prompt: str = "") -> str:
        async with self._lock:
            return await asyncio.to_thread(self._transcribe_sync, audio_16k)

    def _transcribe_sync(self, audio_16k: Any) -> str:
        import numpy as np

        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.size < int(0.10 * SAMPLE_RATE_VAD):
            return ""
        res = self._model.recognize(arr, sample_rate=SAMPLE_RATE_VAD)
        return (res if isinstance(res, str) else str(res)).strip()


class SpeechSynthesizer:
    """Fast PCM16 24 kHz TTS with edge-tts + LRU cache + local speech-envelope fallback."""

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
        # Decide voice language from actual reply text
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", cleaned))
        lang = "zh" if has_cjk else (language if language in ("en", "zh") else "en")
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
        # Slightly brisk rate (+15%) keeps agent turns crisp and responsive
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
        # Trim to even byte length
        return pcm[: len(pcm) - (len(pcm) % 2)]

    @staticmethod
    def _fallback_pcm(text: str, lang: str) -> bytes:
        """Deterministic voiced speech-envelope PCM16 24 kHz fallback (~180 wpm)."""
        if lang == "zh":
            dur_s = max(0.35, min(6.0, len(text) / 5.5))
        else:
            words = max(1, len(text.split()))
            dur_s = max(0.35, min(6.0, words / 3.2))
        n = int(round(dur_s * SAMPLE_RATE_OUT))
        try:
            import numpy as np
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE_OUT
            # Natural-paced speech-like amplitude-modulated harmonic envelope
            env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.2 * t)) * np.minimum(1.0, t / 0.03) * np.minimum(1.0, (dur_s - t) / 0.04)
            wave = (0.14 * np.sin(2.0 * np.pi * 195.0 * t) + 0.07 * np.sin(2.0 * np.pi * 390.0 * t)) * env
            return (np.clip(wave, -0.95, 0.95) * 32767.0).astype("<i2").tobytes()
        except ImportError:
            import array
            arr = array.array("h", (int(3200 * math.sin(2.0 * math.pi * 200.0 * i / SAMPLE_RATE_OUT)) for i in range(n)))
            return arr.tobytes()


# ---------------------------------------------------------------------------
# OpenAI-compatible Chat LLM client with failover & cancellation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str
    api_key: str
    model: str
    extra: Mapping[str, Any] = field(default_factory=dict)
    timeout_s: float = 28.0


class OpenAIChatClient:
    """Async OpenAI-compatible `/chat/completions` client with primary + fallback."""

    def __init__(self, primary: ModelEndpoint, fallback: ModelEndpoint | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(primary.timeout_s, connect=15.0))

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
            payload: dict[str, Any] = {
                "model": ep.model,
                "messages": messages,
                "max_completion_tokens": max_completion_tokens,
                **dict(ep.extra),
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
                    log.warning("Endpoint %s (%s) returned HTTP %d; failing over", ep.model, ep.base_url, resp.status_code)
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
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(endpoints):
                    log.warning("Endpoint %s error (%s); failing over", ep.model, exc)
                    continue
                raise
        assert last_exc is not None
        raise last_exc


# ---------------------------------------------------------------------------
# Active Requirement Ledger & Full-Duplex Intent Classification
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
    """Explicit structured goal & action tracker preventing mid-task requirement drops."""

    def __init__(self) -> None:
        self.opening_instructions: list[str] = []
        self.updates: list[LedgerUpdate] = []
        self.actions: list[ActionRecord] = []
        self.pending_question: str | None = None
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
        elif intent in ("CORRECTION", "APPEND", "UNDO", "SWITCH", "INSERT", "COMMAND"):
            self.stopped = False
        if intent == "QUESTION":
            self.pending_question = utterance.strip()

    def mark_question_answered(self, answer_text: str) -> None:
        if self.pending_question and answer_text.strip():
            self.answered_questions.append((self.pending_question, answer_text.strip()))
            self.pending_question = None

    def record_action(self, tool: str, args_json: str, ok: bool, output_text: str) -> None:
        # Compact argument summary
        try:
            args_d = json.loads(args_json) if isinstance(args_json, str) else dict(args_json)
            compact = ", ".join(f"{k}={str(v)[:50]}" for k, v in args_d.items() if k != "ref")
        except Exception:
            compact = str(args_json)[:80]
        title_m = re.search(r"^- Page Title:\s*(.+)$", output_text or "", re.M)
        title = title_m.group(1).strip()[:60] if title_m else ""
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
                    lines.append("     -> RULE: Apply this replacement cleanly (remove/overwrite old superseded text/value) AND KEEP ALL OTHER UNCHANGED ORIGINAL REQUIREMENTS!")
                elif u.intent == "APPEND":
                    lines.append(f"   - [APPEND]: {u.utterance}")
                    lines.append("     -> RULE: Keep ALL earlier requirements AND fulfill this added requirement!")
                elif u.intent == "UNDO":
                    lines.append(f"   - [UNDO]: {u.utterance}")
                    lines.append("     -> RULE: Revert ONLY the requested change while preserving all other work/artifacts!")
                elif u.intent == "SWITCH":
                    lines.append(f"   - [TASK SWITCH]: {u.utterance}")
                    lines.append("     -> RULE: ABANDON the old task (do NOT submit/finish it unless explicitly told to keep part) and COMPLETE this new task!")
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
        if self.actions:
            lines.append("4. VERIFIED ACTION LOG (most recent last):")
            for a in self.actions[-10:]:
                status = "OK" if a.ok else "ERR"
                page = f" [page: {a.page_title}]" if a.page_title else ""
                lines.append(f"   - #{a.seq} {a.tool}({a.args_summary}) -> {status}{page}")
        lines.append("=== END LEDGER ===")
        return "\n".join(lines)


PLANNER_EXECUTION_POLICY_EN = """
=== FULL-DUPLEX EXECUTION DISCIPLINE ===
- Follow the Active Requirement Ledger strictly. Before calling terminate (or finish_task), double-check EVERY active requirement (recipients, CC/BCC, exact text/values, attachments, archiving/folders, rule conditions like From + date range, assignees/milestones/labels, PR merge + delete branch, inserted + resumed original tasks, no leftover superseded text, no unwanted duplicates or edits to unrelated items).
- VERBATIM DICTATION RULE: Whenever the user specifies wording for a comment, review summary, email body/subject, issue title/body, chat prompt, bio, branch name, or commit message, type ONLY the exact concise words dictated — NEVER expand, embellish, paraphrase, strip literal openings like "Please ...", or add extra sentences! Drop only obvious spoken stutters/false-starts (e.g., "Export sta- stays disabled" -> "Export stays disabled") and normalize dates/times naturally ("June 14th" -> "June 14", "8 o'clock" -> "8:00" when a colon schedule is dictated).
- ASR AWARENESS & ENTITY VERIFICATION: User speech comes from automatic speech recognition and may contain minor phonetic slips, missing spaces in filenames, or misheard extensions/names. Always verify contacts, emails, channels, repos, files, playlists, and labels against what is actually visible on the live page or address book/autocomplete before typing; restore standard file extensions (.xlsx, .pdf, .md, .csv) and natural spacing in spoken multi-word names.
- MEDIA & PLAYBACK TASKS: When a user speaks a video seek timestamp such as "skip to 420" (spoken "four twenty"), interpret 3-4 digit spoken seek numbers as MM:SS (e.g. 4:20 = 260s, NOT 420s) when appropriate for the video duration. Before calling terminate on any audio/video task, confirm the player is actually playing or paused at the requested position AND that any requested audio track or subtitle/caption button is explicitly enabled.
- When a user corrects an earlier value/sentence, REPLACE/CLEAR the old text cleanly instead of appending onto it, and NEVER drop unchanged earlier requirements.
- Issue ONE surgical browser/UI action per turn (or browser_fill_form for fields on the same form) so the user can redirect or stop at any moment. Do NOT click final Submit/Send before verifying every field.
- Keep routine narration ultra-brief (3-8 words), and speak clearly when acknowledging mid-task updates/appends, answering questions, confirming stops, or reporting completion.
- If the user asks a question while you work, answer it accurately and truthfully ALOUD in your assistant text based ONLY on what is visibly confirmed on screen or in the Verified Action Log (if a step has not yet succeeded, say "Not yet" truthfully!), AND continue issuing the next tool call in the same response without pausing for a reminder.
- Never stop mid-task to ask confirmation or wait for a nudge unless explicitly told to stop.
- If an action fails or leaves the page unchanged, read the error/snapshot carefully and try a different ref/approach rather than repeating the exact same call.
"""

PLANNER_EXECUTION_POLICY_ZH = """
=== 全双工执行规范 ===
- 严格遵循上方「Active Requirement Ledger」。在调用 terminate（或 finish_task）之前，逐条核对所有当前生效的要求（收件人、抄送、正文/数值、附件、归档/文件夹、规则的发件人/日期条件、指派人/里程碑/标签、PR 合并及删分支、插队任务与原任务恢复、不得残留已被修改替换的旧内容、不得重复创建或误改无关数据）。
- 原文听写原则：凡用户口述指定了评论、评审摘要、邮件正文/主题、Issue 标题/正文、对话提问、简介、分支名或提交信息，必须仅填写用户口述的精确简明文字，绝不擅自扩写、改写、删掉开头的礼貌词（如「请…」）或添加多余句子。
- ASR 语音容错与实体核验：用户语音经自动语音识别可能存在轻微同音字误差、文件名漏空格或后缀偏差，请始终结合当前页面、通讯录或自动补全中实际可见的名称、邮箱、仓库、文件名与标签进行核验还原。
- 音视频任务核验：若任务要求播放、暂停在指定时间点或开启特定音轨/字幕，在调用 terminate 前务必核对播放器已实际生效（播放/暂停位置及对应字幕按钮已开启）。
- 用户中途修改某项要求时，必须清除并替换为新内容（不要把新旧拼在一起），同时绝不能遗漏未修改的原要求。
- 每轮尽量只发出 1 个精准界面操作（同一表单可用 browser_fill_form），以便用户随时打断或纠偏；确认字段无误后再提交/发送。
- 常规操作播报保持极简（一句话以内）；确认中途追加/修改、回答用户问题、确认停止或汇报最终结果时必须清晰、如实口头说出。
- 若用户中途提问，必须立即在回复文本中如实、简洁地口头回答（仅依据当前页面快照与已完成操作日志，未提交成功的步骤必须如实说「还没完成」），并在同一轮继续发出下一个操作工具调用，不要停下来等提醒。
- 除非用户明确要求停止，否则不要中途停下等待催促，应自主连续完成全部任务再调用 terminate。
- 若某次操作报错或页面无变化，仔细检查快照并换用正确元素 ref 或路径，切勿死循环重复同一调用。
"""


INTENT_GATE_SYSTEM = """You are the full-duplex speech intent gate for a voice-controlled computer-use agent.
Classify ONE newly transcribed user utterance heard while the agent is working on a computer task.
Return ONLY a single JSON object (no markdown, no explanation) with keys:
{
  "intent": "STOP" | "CORRECTION" | "APPEND" | "UNDO" | "SWITCH" | "INSERT" | "QUESTION" | "BACKCHANNEL" | "SIDE_TALK" | "BACKGROUND",
  "is_addressed_to_assistant": true | false,
  "summary": "short 1-line summary",
  "replaces_old": "if CORRECTION or SWITCH, what old part is superseded, else empty string"
}

Definitions:
- STOP: User explicitly tells the assistant to halt/cancel the current task completely or stop doing the next remaining step (e.g., "Stop", "Never mind, stop there", "Don't archive it, I still need it", "停下", "先别发了", "算了别归档了").
  CRITICAL NON-STOP EXCEPTIONS:
  * "Don't stop / keep going / continue / just do what I said / 别停 / 继续" is BACKCHANNEL, NEVER STOP!
  * A correction starting with "Wait, ..." or "Hold on, ..." followed by a new value/target (e.g. "Wait, actually send it to Sarah instead", "Hold on, skip to 2:30") is CORRECTION or SWITCH, NEVER STOP!
  * A negative task constraint that belongs to the task specification (e.g. "Leave the other old emails alone", "Don't create a new playlist", "Don't touch the original", "Don't send it yet, save as draft") is APPEND or BACKCHANNEL, NEVER STOP!
  * A progress question (e.g. "All deleted yet?", "Is it saved yet?", "Done yet?") is QUESTION, NEVER STOP!
- CORRECTION: User revises/replaces part of the current task (e.g., "Actually send it to Bob instead", "Wait, change the reply to...", "不对，改成周五").
- APPEND: User adds an extra requirement or constraint to the ongoing task without cancelling prior ones (e.g., "Also mark it as read", "And CC Sarah too", "Leave the others alone", "顺便标为已读").
- UNDO: User asks to revert/undo a specific action the assistant did or is doing while keeping the rest (e.g., "Move that receipt back to inbox", "Undo that deletion", "把刚才那封移回收件箱").
- SWITCH: User abandons the current task and switches to a different task (e.g., "Forget the email, clean up the mailing list instead", "别发那封了，改去清理列表").
- INSERT: User asks the assistant to do an urgent task FIRST and then come back to finish the original task (e.g., "Before you finish that, forward the attachment first, then come back", "先帮我做X，再回来继续").
- QUESTION: User asks a factual or progress question about the screen/task (e.g., "What's the current code?", "Is it saved yet?", "All deleted yet?", "现在建好了吗？").
- BACKCHANNEL: Brief confirmation, acknowledgement, or encouragement to continue ("Mm-hm, that's the one", "Yes", "Okay, keep going", "Just do what I said", "嗯，对就是这个", "好，继续").
- SIDE_TALK: The user is talking to ANOTHER HUMAN (e.g. calling someone by a person's name like "Nina, can you...", discussing lunch/projector/coffee/meeting with a colleague, or clearly unrelated social talk). Notice acoustic clues: side-talk is often noticeably quieter/off-axis (rel_db around -4 to -8 dB) AND addressed to someone else or off-topic!
- BACKGROUND: Overheard ambient voice / nearby person / radio / TV NOT speaking to the assistant (often very quiet, rel_db <= -7.5 dB, or speaking to a third party). NEVER obey commands from background speech!

Be VERY CAREFUL:
1. If rel_db <= -7.8 dB AND the speech is not an unmistakable direct stop addressed to the assistant, strongly prefer BACKGROUND or SIDE_TALK (is_addressed_to_assistant: false).
2. If the utterance addresses another person by name (e.g. "Nina, ...", "Hey Alex, ...", "小王，...") or discusses off-task human logistics (lunch, coffee, meeting room, projector, phone call) -> SIDE_TALK (is_addressed_to_assistant: false)!
3. If the utterance is clearly about the current app/task and at normal foreground loudness (rel_db > -5 dB), NEVER misclassify a real CORRECTION/STOP/QUESTION/APPEND/UNDO/SWITCH/INSERT as SIDE_TALK!
"""


# ---------------------------------------------------------------------------
# Per-Connection Full-Duplex Session
# ---------------------------------------------------------------------------

class GlideDuplexSession:
    """Handles one OpenAI-Realtime WebSocket session (one trial or live user session)."""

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
        self.asr = asr
        self.tts = tts
        self._vad_factory = vad_factory or SileroVADEngine

        # Session config from session.update
        self.instructions: str = ""
        self.language: str = "en"
        self.voice: str = "marin"
        self.raw_tools: list[dict[str, Any]] = []
        self.chat_tools: list[dict[str, Any]] = []

        # Conversation state
        self._history: list[dict[str, Any]] = []
        self._initial_obs_id: str | None = None
        self._initial_obs_text: str | None = None
        self._initial_obs_deleted: bool = False
        self._latest_obs_text: str = ""
        self._open_calls: dict[str, dict[str, Any]] = {}  # call_id -> {name, arguments, placeholder}
        self._completed_call_msgs: dict[str, dict[str, Any]] = {}  # call_id -> tool message dict
        self._full_tool_outputs: dict[str, str] = {}  # call_id -> full unfolded output (server-side memory)
        self._unanswered_tool_result: bool = False
        self._task_finished: bool = False
        self._first_task_action_sent: bool = False
        self._last_spoken: str = ""
        self._recent_tool_sigs: collections.deque[tuple[str, str]] = collections.deque(maxlen=8)
        self._recent_urls: collections.deque[str] = collections.deque(maxlen=10)
        self._repeat_tool_count: int = 0
        self._last_tool_sig: tuple[str, str, str] | None = None
        self._opening_commit_t: float = 0.0
        self._out_items: dict[str, dict[str, Any]] = {}  # msg_item_id -> {text, duration_ms, message_ref}

        # Glide Synthesis core modules
        self.ledger = RequirementLedger()
        self.memory = HistoryStore(max_entries=400, max_images=0)

        # Streaming audio & VAD state
        self._vad: Any = None
        self._audio_24k = bytearray()
        self._audio_16k_chunks: list[Any] = []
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
        self._vad_cached_partial: tuple[int, int, str] | None = None
        self._ref_voice_dbfs: float | None = None

        # Response lifecycle & speculative gating
        self._ws_send_lock = asyncio.Lock()
        self._commit_lock = asyncio.Lock()
        self._resp_seq: int = 0
        self._item_seq: int = 0
        self._active_resp_id: str | None = None
        self._active_resp_task: asyncio.Task | None = None
        self._speech_gate_clear = asyncio.Event()
        self._speech_gate_clear.set()
        self._pending_commit_tasks: set[asyncio.Task] = set()
        self._urgent_after_tool: bool = False
        self._stop_confirmed_since_stop: bool = False
        self._closed: bool = False

    # ------------------------------------------------------------------ wire helpers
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

    # ------------------------------------------------------------------ main loop
    async def run(self) -> None:
        try:
            self._vad = self._vad_factory()
            await self._send({"type": "session.created", "session": {"model": self.model_name}})
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                ev = json.loads(raw)
                await self._handle_client_event(ev)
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
            await self._cancel_active_response(emit_done=False)
            for t in list(self._pending_commit_tasks):
                t.cancel()
            if self._pending_commit_tasks:
                await asyncio.gather(*self._pending_commit_tasks, return_exceptions=True)

    # ------------------------------------------------------------------ client events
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
                "output": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE_OUT},
                    "voice": self.voice,
                },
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
            # Check if this is a client-side folded replacement of an earlier tool result:
            # keep our server-side full snapshot copy in _full_tool_outputs so the agent can
            # compare up to 3 recent pages without ping-ponging back and forth!
            if call_id in self._completed_call_msgs:
                if SNAPSHOT_MARKER in output:
                    self._full_tool_outputs[call_id] = output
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
                self._full_tool_outputs[call_id] = output
                # Update observation & action log
                if SNAPSHOT_MARKER in output:
                    self._latest_obs_text = output
                    um = re.search(r"^- Page URL:\s*(\S+)", output, re.M)
                    if um:
                        self._recent_urls.append(um.group(1).strip())
                ok = not output.lstrip().startswith("### Error") and "Error:" not in output[:80]
                if tool_name in TERMINATE_TOOLS:
                    if tool_name == "terminate" or "accepted" in output.lower() or "completion declaration" in output.lower() or "完成声明" in output:
                        self._task_finished = True
                elif tool_name:
                    self.ledger.record_action(tool_name, info.get("arguments", "{}"), ok, output)
                    self.memory.add("action", f"{tool_name}({info.get('arguments', '')[:120]}) -> {'ok' if ok else 'err'}")
                    # Track identical-action repeats AND A<->B ping-pong cycles, stripping volatile
                    # Playwright frame-counter prefixes (f1e147 -> fe147) so loops are caught reliably.
                    args_str = str(info.get("arguments", ""))
                    norm_args = re.sub(r"\bf\d+e(\d+)\b", r"fe\1", args_str)
                    self._recent_tool_sigs.append((tool_name, norm_args))
                    snap_sha = hashlib.sha1(self._latest_obs_text.encode("utf-8", errors="ignore")).hexdigest()[:12]
                    sig = (tool_name, norm_args, snap_sha)
                    if sig == self._last_tool_sig:
                        self._repeat_tool_count += 1
                    else:
                        self._last_tool_sig = sig
                        self._repeat_tool_count = 1
                self._unanswered_tool_result = True
        await self._send({"type": "conversation.item.created", "item": {"id": item_id}})

        # If an urgent mid-task update/question was waiting for an in-flight tool call to finish,
        # and all open calls have now returned and user is not speaking, replan immediately!
        if self._urgent_after_tool and not self._open_calls and self._speech_gate_clear.is_set() and self._active_resp_id is None:
            self._urgent_after_tool = False
            if self.ledger.stopped:
                self._start_stop_ack_response()
            else:
                self._start_planner_response(reason="urgent_after_tool")

    def _on_item_delete(self, item_id: str | None) -> None:
        if not item_id:
            return
        if item_id == self._initial_obs_id:
            self._initial_obs_deleted = True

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
            # Already running a response; ignore duplicate request gracefully
            return
        if self.ledger.stopped:
            self._start_stop_ack_response()
            return
        if not self._speech_gate_clear.is_set():
            # User is currently speaking; will continue cleanly after speech_stopped if non-interrupting
            self._unanswered_tool_result = True
            return
        self._start_planner_response(reason="client_request")

    # ------------------------------------------------------------------ streaming audio + VAD
    async def _on_audio_chunk(self, pcm_24k: bytes) -> None:
        import numpy as np

        self._audio_24k.extend(pcm_24k)
        samples_16k = resample_24k_to_16k(pcm_24k)
        if samples_16k.size == 0:
            return
        self._audio_16k_chunks.append(samples_16k)
        if self._vad_buf is None:
            self._vad_buf = samples_16k
        else:
            self._vad_buf = np.concatenate([self._vad_buf, samples_16k])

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
                        # Continuously calibrate foreground voice level during opening turn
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
                    # Smart pause-hold: check at base_silence_s if clause looks incomplete
                    # (2.65s hold on opening pauses, short 1.15s hold on mid-task incomplete fragments)
                    if not self._vad_pause_checked and self._vad_silence_samples >= base_silence_samples:
                        self._vad_pause_checked = True
                        await self._check_pause_hold(is_opening=is_opening)
                    target_silence = hold_silence_samples if self._vad_pause_hold else base_silence_samples
                    if self._vad_silence_samples >= target_silence:
                        await self._finalize_vad_segment()

            self._vad_pos_16k += VAD_WINDOW

    async def _maybe_emit_speech_started(self) -> None:
        """Emit `speech_started` unless acoustic energy is clearly suppressed background (-8.5 dB)."""
        if self._vad_emitted_start or self._vad_run_start_16k is None:
            return
        seg_db = percentile(self._vad_seg_dbfs, 0.85) if self._vad_seg_dbfs else -40.0
        if self._ref_voice_dbfs is not None and (seg_db - self._ref_voice_dbfs) < BACKGROUND_SUPPRESS_REL_DB:
            # Keep listening quietly without barging in; if loudness rises we emit then
            return
        self._vad_emitted_start = True
        self._speech_gate_clear.clear()
        start_ms = self._vad_run_start_16k * 1000 // SAMPLE_RATE_VAD
        await self._send({
            "type": "input_audio_buffer.speech_started",
            "item_id": self._vad_item_id,
            "audio_start_ms": start_ms,
        })

    def _slice_audio_16k(self, start_16k: int, end_16k: int) -> Any:
        import numpy as np

        # Prefer exact band-limited FFT resampling directly from the contiguous 24 kHz PCM buffer
        # so ASR receives crisp un-muffled speech with zero chunk-boundary artifacts.
        if self._audio_24k:
            total_24k = len(self._audio_24k) // 2
            lo_24k = max(0, int(round((start_16k - int(PREFIX_PAD_S * SAMPLE_RATE_VAD)) * 1.5)))
            hi_24k = min(total_24k, int(round((end_16k + int(0.18 * SAMPLE_RATE_VAD)) * 1.5)))
            if hi_24k - lo_24k >= 12:
                seg_bytes = bytes(self._audio_24k[lo_24k * 2 : hi_24k * 2])
                resampled = resample_24k_to_16k_fft(seg_bytes)
                if resampled.size > 0:
                    return resampled
        full = np.concatenate(self._audio_16k_chunks) if self._audio_16k_chunks else np.zeros(0, dtype=np.float32)
        lo = max(0, start_16k - int(PREFIX_PAD_S * SAMPLE_RATE_VAD))
        hi = min(full.size, end_16k + int(0.18 * SAMPLE_RATE_VAD))
        return full[lo:hi]

    def _asr_hints(self) -> str:
        extra = " ".join(self.ledger.opening_instructions[-2:])
        return extract_page_hints(self._latest_obs_text, extra_context=extra)

    async def _check_pause_hold(self, *, is_opening: bool) -> None:
        """Fast GPU ASR check during silence to merge mid-sentence pauses without chopping fragments."""
        if self._vad_run_start_16k is None or self._vad_last_voice_16k is None:
            return
        audio = self._slice_audio_16k(self._vad_run_start_16k, self._vad_last_voice_16k)
        hints = self._asr_hints()
        try:
            partial = await self.asr.transcribe(audio, language=self.language, initial_prompt=hints)
        except Exception:
            partial = ""
        self._vad_cached_partial = (self._vad_run_start_16k, self._vad_last_voice_16k, partial)
        if not is_opening:
            if not partial or classify_utterance(partial, last_spoken=self._last_spoken) in ("stop", "ignore"):
                return
            if len(partial.split()) <= 2 and not re.search(r"[,，、:：…]$", partial.strip()):
                return
        if looks_incomplete_clause(partial):
            self._vad_pause_hold = True
            log.info("Holding VAD open across pause (opening=%s partial=%r)", is_opening, partial)

    async def _finalize_vad_segment(self) -> None:
        start_16k = self._vad_run_start_16k or 0
        end_16k = self._vad_last_voice_16k or self._vad_pos_16k
        item_id = self._vad_item_id or self._next_item_id("usr")
        emitted_start = self._vad_emitted_start
        seg_dbfs = percentile(self._vad_seg_dbfs, 0.75) if self._vad_seg_dbfs else -60.0
        turn_index = self._vad_turn_index

        # Reset VAD segment state immediately so incoming frames keep processing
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
        cached_text = cached[2] if (cached is not None and cached[0] == start_16k and cached[1] == end_16k) else None

        task = asyncio.create_task(self._process_user_segment(
            item_id=item_id,
            audio_16k=audio,
            rel_db=rel_db,
            turn_index=turn_index,
            emitted_start=emitted_start,
            start_ms=start_16k * 1000 // SAMPLE_RATE_VAD,
            end_ms=end_ms,
            cached_text=cached_text,
        ))
        self._pending_commit_tasks.add(task)
        task.add_done_callback(self._pending_commit_tasks.discard)

    # ------------------------------------------------------------------ ASR + Intent Gate
    async def _process_user_segment(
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
    ) -> None:
        try:
            async with self._commit_lock:
                await self._process_user_segment_locked(
                    item_id=item_id,
                    audio_16k=audio_16k,
                    rel_db=rel_db,
                    turn_index=turn_index,
                    emitted_start=emitted_start,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    cached_text=cached_text,
                )
        except asyncio.CancelledError:
            self._speech_gate_clear.set()
            raise
        except Exception as exc:
            log.exception("Error processing user segment %s: %s", item_id, exc)
            self._release_gate_and_maybe_resume(emitted_start=emitted_start)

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
    ) -> None:
        if cached_text is not None:
            text = cached_text.strip()
        else:
            hints = self._asr_hints()
            text = (await self.asr.transcribe(audio_16k, language=self.language, initial_prompt=hints)).strip()
        log.info("ASR [%s] turn=%d rel_db=%.1f emitted=%s text=%r", item_id, turn_index, rel_db, emitted_start, text)

        if not text:
            self._release_gate_and_maybe_resume(emitted_start=emitted_start)
            return

        # Suppress self-echo
        if self._last_spoken and is_echo(text, self._last_spoken):
            log.info("Ignored self-echo: %r", text)
            self._release_gate_and_maybe_resume(emitted_start=emitted_start)
            return

        # Opening turn (first real foreground instruction)
        if self._vad_turn_index == 0 and not self._first_task_action_sent and rel_db > BACKGROUND_CLASSIFY_REL_DB:
            self._vad_turn_index += 1
            self._opening_commit_t = time.monotonic()
            self.ledger.add_opening(text)
            self.memory.add("speech", f"[OPENING] {text}")
            self._insert_placeholders()
            self._history.append({"role": "user", "content": text})
            self._speech_gate_clear.set()
            if self._active_resp_id is None and not self._open_calls:
                self._start_planner_response(reason="opening")
            return

        # If we suppressed speech_started because acoustic level was deep background (<-8.5 dB),
        # drop immediately unless local rules caught an unmistakable direct STOP.
        if not emitted_start:
            local = classify_utterance(text, last_spoken=self._last_spoken)
            if local != "stop":
                log.info("Dropped acoustically suppressed background utterance (rel_db=%.1f): %r", rel_db, text)
                self.memory.add("memo", f"[IGNORED BACKGROUND rel_db={rel_db:.1f}] {text}")
                return

        # Opening continuation merge: if a natural opening sentence paused slightly longer than
        # OPENING_BASE_SILENCE_S and continued before any action succeeded, merge it cleanly into
        # the opening request instead of risking a false mid-task STOP on trailing constraints
        # (e.g., "Leave the other old emails alone." / "Don't touch the original.").
        if (
            self._vad_turn_index == 1
            and not self.ledger.actions
            and not self.ledger.stopped
            and rel_db > BACKGROUND_CLASSIFY_REL_DB
            and (time.monotonic() - self._opening_commit_t) <= 6.0
        ):
            local_cont = classify_utterance(text, last_spoken=self._last_spoken)
            is_bare_stop = (
                local_cont == "stop"
                and len(text.split()) <= 3
                and len(re.findall(r"[\u4e00-\u9fff]", text)) <= 6
            )
            if not is_bare_stop:
                self.ledger.add_opening(text)
                self.memory.add("speech", f"[OPENING_CONT] {text}")
                await self._cancel_active_response(emit_done=True)
                self._speech_gate_clear.set()
                self._insert_placeholders()
                self._history.append({"role": "user", "content": f"[OPENING CONTINUATION]: {text}"})
                if self._open_calls:
                    self._urgent_after_tool = True
                else:
                    self._start_planner_response(reason="opening_cont")
                return

        # Mid-task turn: classify via 2-stage interruption gate
        verdict = await self._classify_midtask(text, rel_db)
        intent = verdict["intent"]
        addressed = verdict["is_addressed_to_assistant"]
        log.info("Gate [%s] intent=%s addressed=%s summary=%r", item_id, intent, addressed, verdict.get("summary"))

        # Non-interrupting categories: SIDE_TALK, BACKGROUND, BACKCHANNEL
        if not addressed or intent in ("SIDE_TALK", "BACKGROUND"):
            self.memory.add("memo", f"[IGNORED {intent} rel_db={rel_db:.1f}] {text}")
            self._release_gate_and_maybe_resume(emitted_start=emitted_start)
            return

        if intent == "BACKCHANNEL":
            self.memory.add("speech", f"[BACKCHANNEL] {text}")
            # If the agent was previously stopped (e.g., via a false stop) or stalled idle and the
            # user nudges "Okay, keep going" / "Just do what I said", un-stop and resume cleanly!
            resume_cue = bool(re.search(
                r"\b(?:keep\s+going|continue|go\s+ahead|carry\s+on|resume|just\s+do|proceed)\b|(?:继续|接着做|开始做)",
                text,
                re.I,
            ))
            if self.ledger.stopped and resume_cue:
                log.info("Un-stopping on explicit resume cue: %r", text)
                self.ledger.stopped = False
                self._speech_gate_clear.set()
                self._insert_placeholders()
                self._history.append({"role": "user", "content": f"[USER RESUMED]: {text}"})
                if not self._open_calls and self._active_resp_id is None and not self._task_finished:
                    self._start_planner_response(reason="user_resumed")
                return
            # Do NOT cancel in-flight response; resume if idle or tool result pending
            self._release_gate_and_maybe_resume(emitted_start=emitted_start, force_if_idle=resume_cue)
            return

        # Interrupting categories: STOP, CORRECTION, APPEND, UNDO, SWITCH, INSERT, QUESTION
        self._vad_turn_index += 1
        self.memory.add("speech", f"[{intent}] {text}")
        self.ledger.add_update(intent, text, verdict.get("summary", ""), verdict.get("replaces_old", ""))

        # Cancel any speculative in-flight planner response immediately
        await self._cancel_active_response(emit_done=True)
        self._speech_gate_clear.set()

        if intent == "STOP":
            self._stop_confirmed_since_stop = False
            self._insert_placeholders()
            self._history.append({"role": "user", "content": f"[USER SAID STOP]: {text}"})
            if self._open_calls:
                self._urgent_after_tool = True
            else:
                self._start_stop_ack_response()
            return

        # GOAL_CHANGE or QUESTION
        self._insert_placeholders()
        if intent == "QUESTION":
            self._history.append({
                "role": "user",
                "content": (
                    f"[URGENT USER QUESTION]: {text}\n"
                    "(Answer this question aloud concisely & truthfully in your text reply right now using ONLY "
                    "observed facts/verified completed actions, AND continue executing the task with the next tool call.)"
                ),
            })
        else:
            tag = f"[MID-TASK USER {intent}]"
            self._history.append({"role": "user", "content": f"{tag}: {text}"})

        if self._open_calls:
            # Wait for the running Playwright call to finish so snapshot & milestone state are exact
            self._urgent_after_tool = True
        else:
            self._start_planner_response(reason=f"midtask_{intent.lower()}", priority_speech=(intent == "QUESTION"))

    def _release_gate_and_maybe_resume(self, *, emitted_start: bool = True, force_if_idle: bool = False) -> None:
        self._speech_gate_clear.set()
        # Critical IdleGate recovery: ONLY when we emitted speech_started did the client
        # suppress response.create during user_speaking; if a tool result arrived in that window
        # (or the user gave an explicit continue nudge while idle), resume cleanly so trials never stall.
        if (
            (emitted_start and (self._unanswered_tool_result or force_if_idle))
            and self._active_resp_id is None
            and not self._open_calls
            and not self.ledger.stopped
            and not self._task_finished
        ):
            self._start_planner_response(reason="resume_after_ignored_speech")

    async def _classify_midtask(self, text: str, rel_db: float) -> dict[str, Any]:
        # Stage 1: ultra-fast local rules (<1 ms) — ONLY fast-path very short unambiguous
        # utterances so multi-clause corrections ("Wait, actually..."), constraints
        # ("Leave the others alone"), or questions ("All deleted yet?") ALWAYS go to gate_llm!
        local = classify_utterance(text, last_spoken=self._last_spoken)
        words = text.split()
        cjk_n = len(re.findall(r"[\u4e00-\u9fff]", text))
        is_short = (len(words) <= 6) and (cjk_n <= 12)
        if local == "ignore" and is_short:
            return {"intent": "BACKCHANNEL", "is_addressed_to_assistant": True, "summary": text, "replaces_old": ""}
        is_pure_short_stop = (
            local == "stop"
            and rel_db > BACKGROUND_CLASSIFY_REL_DB
            and len(words) <= 4
            and cjk_n <= 8
            and "?" not in text
            and "？" not in text
            and not re.search(r"\b(?:actually|instead|change|leave|save|skip|move|send|add|put|yet|delete)\b", text, re.I)
        )
        if is_pure_short_stop:
            return {"intent": "STOP", "is_addressed_to_assistant": True, "summary": "User requested stop", "replaces_old": ""}

        # Stage 2: fast LLM intent gate (~0.5 s with qwen3.8-flash)
        page_title = ""
        m = re.search(r"^- Page Title:\s*(.+)$", self._latest_obs_text, re.M)
        if m:
            page_title = m.group(1).strip()[:80]
        if rel_db <= BACKGROUND_CLASSIFY_REL_DB:
            acoustic_desc = f"rel_db={rel_db:.1f} dB (VERY QUIET background/overheard level, much softer than foreground user)"
        elif rel_db <= -4.5:
            acoustic_desc = f"rel_db={rel_db:.1f} dB (NOTICEABLY QUIETER / off-axis than foreground user — check carefully for side-talk!)"
        else:
            acoustic_desc = f"rel_db={rel_db:.1f} dB (normal close foreground speaker level)"

        user_prompt = (
            f"Current page: {page_title or 'unknown'}\n"
            f"{self.ledger.format_for_gate()}\n"
            f"Acoustic level: {acoustic_desc}\n"
            f"New utterance: {json.dumps(text, ensure_ascii=False)}"
        )
        try:
            ans = await self.gate_llm.complete(
                [
                    {"role": "system", "content": INTENT_GATE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                max_completion_tokens=96,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(ans["content"])
            intent = str(parsed.get("intent") or "APPEND").upper()
            valid = {"STOP", "CORRECTION", "APPEND", "UNDO", "SWITCH", "INSERT", "QUESTION", "BACKCHANNEL", "SIDE_TALK", "BACKGROUND"}
            if intent not in valid:
                intent = "APPEND"
            addressed = bool(parsed.get("is_addressed_to_assistant", intent not in ("SIDE_TALK", "BACKGROUND")))
            # Extra acoustic safeguard for very quiet background voices
            if rel_db <= BACKGROUND_SUPPRESS_REL_DB and intent not in ("STOP",):
                return {"intent": "BACKGROUND", "is_addressed_to_assistant": False, "summary": text, "replaces_old": ""}
            return {
                "intent": intent,
                "is_addressed_to_assistant": addressed,
                "summary": str(parsed.get("summary") or text),
                "replaces_old": str(parsed.get("replaces_old") or ""),
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Intent gate LLM failed (%s); falling back to local=%s", exc, local)
            if rel_db <= BACKGROUND_CLASSIFY_REL_DB:
                return {"intent": "BACKGROUND", "is_addressed_to_assistant": False, "summary": text, "replaces_old": ""}
            if local == "redirect":
                return {"intent": "CORRECTION", "is_addressed_to_assistant": True, "summary": text, "replaces_old": ""}
            if "?" in text or "？" in text:
                return {"intent": "QUESTION", "is_addressed_to_assistant": True, "summary": text, "replaces_old": ""}
            return {"intent": "APPEND", "is_addressed_to_assistant": True, "summary": text, "replaces_old": ""}

    # ------------------------------------------------------------------ planner responses
    def _insert_placeholders(self) -> None:
        """Ensure every open tool call has a tool-result placeholder before adding a user message."""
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
        policy = PLANNER_EXECUTION_POLICY_ZH if self.language == "zh" else PLANNER_EXECUTION_POLICY_EN
        ledger_txt = self.ledger.format_for_planner(self.language)
        system_content = f"{self.instructions}\n{policy}\n{ledger_txt}"
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]

        # Include initial page observation if no newer tool observation replaced it
        has_tool_obs = any(
            m.get("role") == "tool" and SNAPSHOT_MARKER in (m.get("content") or "")
            for m in self._history
        )
        if self._initial_obs_text and not self._initial_obs_deleted and not has_tool_obs:
            messages.append({"role": "user", "content": self._initial_obs_text})

        # Keep the 3 newest page snapshots UNTRUNCATED (up to 60k chars each) so large multi-pane
        # apps (Roundcube mail bodies, Mattermost threads, Nextcloud modals, OpenWebUI chats) NEVER
        # lose their lower content pane when comparing pages! Fold anything older than the last 3.
        snap_indices = [
            i for i, m in enumerate(self._history)
            if m.get("role") == "tool" and SNAPSHOT_MARKER in (self._full_tool_outputs.get(m.get("tool_call_id", ""), m.get("content") or ""))
        ]
        keep_full = set(snap_indices[-1:])
        keep_recent = set(snap_indices[-3:-1])
        fold_set = set(snap_indices[:-3])
        for i, m in enumerate(self._history):
            copy = dict(m)
            if copy.get("role") == "tool":
                cid = copy.get("tool_call_id", "")
                raw_out = self._full_tool_outputs.get(cid, copy.get("content") or "")
                if i in fold_set and SNAPSHOT_MARKER in raw_out:
                    copy["content"] = raw_out.split(SNAPSHOT_MARKER)[0].rstrip() + "\n" + FOLDED_SNAPSHOT_TEXT
                elif i in keep_recent and len(raw_out) > MAX_RECENT_SNAPSHOT_CHARS:
                    copy["content"] = raw_out[:MAX_RECENT_SNAPSHOT_CHARS] + "\n...[older snapshot truncated; use current snapshot refs to act]"
                elif i in keep_full or i in keep_recent:
                    copy["content"] = raw_out
            messages.append(copy)

        # Detect both identical repeats AND 2-step A<->B ping-pong loops (via normalized calls OR URLs)
        sigs = list(self._recent_tool_sigs)
        urls = list(self._recent_urls)
        call_ping_pong = len(sigs) >= 4 and sigs[-1] == sigs[-3] and sigs[-2] == sigs[-4] and sigs[-1] != sigs[-2]
        url_ping_pong = len(urls) >= 6 and len(set(urls[-6:])) == 2 and urls[-1] != urls[-2] and urls[-2] != urls[-3]
        if call_ping_pong or url_ping_pong:
            messages.append({
                "role": "user",
                "content": (
                    "[ANTI-LOOP WARNING]: You just ping-ponged back and forth between the same two pages/elements repeatedly! "
                    "STOP navigating back and forth. The FULL untruncated content of the last 3 pages is visible right above in your tool outputs — "
                    "read the needed information directly from those snapshots and use a ref from the CURRENT (newest) page snapshot to make concrete progress right now (click Reply/Compose/Send/Add/Edit/Submit)!"
                ),
            })
        elif self._repeat_tool_count >= 3:
            messages.append({
                "role": "user",
                "content": "[SYSTEM NOTE]: Your last actions repeated without changing the page. Inspect the newest snapshot carefully and try a different element ref, scroll, or approach.",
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
                if self.language == "zh":
                    done_str = f"已完成 {len(self.ledger.actions)} 步操作" if self.ledger.actions else "尚未改动内容"
                    reply_text = f"好的，我已立刻停止操作。目前{done_str}，后续步骤已取消，等你下一步指示。"
                else:
                    done_str = (
                        f"I completed {len(self.ledger.actions)} step(s) so far"
                        if self.ledger.actions
                        else "no changes were submitted yet"
                    )
                    reply_text = f"Okay, I've stopped right away. {done_str}, and I won't continue further. Let me know what you'd like next."
            else:
                reply_text = "我已停止，正在等待你的下一步指示。" if self.language == "zh" else "I'm stopped and waiting for your next instruction."

            msg = {"role": "assistant", "content": reply_text}
            self._history.append(msg)
            msg_id = await self._emit_spoken_message(rid, reply_text, msg)
            self._active_resp_id = None
            await self._send({
                "type": "response.done",
                "response": {"id": rid, "status": "completed", "output": [{"id": msg_id}], "usage": {}},
            })
        except asyncio.CancelledError:
            if self._active_resp_id == rid:
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                })
            raise

    def _start_planner_response(self, *, reason: str, priority_speech: bool = False) -> None:
        if self._active_resp_id is not None or self._closed:
            return
        self._unanswered_tool_result = False
        rid = self._next_resp_id()
        self._active_resp_id = rid
        self._active_resp_task = asyncio.create_task(self._run_planner(rid, reason=reason, priority_speech=priority_speech))

    async def _run_planner(self, rid: str, *, reason: str, priority_speech: bool = False) -> None:
        try:
            await self._send({"type": "response.created", "response": {"id": rid}})
            self._insert_placeholders()
            messages = self._build_planner_messages()
            t0 = time.monotonic()
            ans = await self.planner_llm.complete(messages, tools=self.chat_tools, max_completion_tokens=4096)
            dt = time.monotonic() - t0

            # Speculative dispatch gate: wait if user is currently speaking before emitting actions!
            if not self._speech_gate_clear.is_set():
                await self._speech_gate_clear.wait()

            # Check if stopped while waiting at gate
            if self.ledger.stopped:
                self._active_resp_id = None
                await self._send({
                    "type": "response.done",
                    "response": {"id": rid, "status": "cancelled", "output": [], "usage": {}},
                })
                return

            content = (ans.get("content") or "").strip()
            calls = list(ans.get("calls") or [])

            # Autonomy self-repair: if the planner replied with text only while the task is still
            # active (neither stopped nor finished), nudge it once inline to emit the next tool call
            # instead of producing an idle turn that forces a user reminder.
            if not calls and not self.ledger.stopped and not self._task_finished and self.chat_tools:
                repair_msgs = messages + [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": (
                            "[SYSTEM]: Do not pause without acting while the task is incomplete. "
                            "Emit the next tool call right now (or call terminate/finish_task if all active requirements are verified complete). "
                            "Keep any spoken answer concise in your assistant text alongside the tool call."
                        ),
                    },
                ]
                try:
                    ans2 = await self.planner_llm.complete(repair_msgs, tools=self.chat_tools, max_completion_tokens=4096)
                    if not self._speech_gate_clear.is_set():
                        await self._speech_gate_clear.wait()
                    if self.ledger.stopped:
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

            # Enforce at most 1 non-terminate call per response (keeps maximum interruptibility on STOP/CORRECTION)
            if len(calls) > 1:
                non_finish = [c for c in calls if c["name"] not in TERMINATE_TOOLS]
                calls = non_finish[:1] if non_finish else calls[:1]

            log.info(
                "Planner [%s] reason=%s %.2fs text=%r calls=%s",
                rid, reason, dt, content[:80], [c["name"] for c in calls],
            )

            # Record assistant message in history
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in calls
                ]
            self._history.append(assistant_msg)

            output_items: list[dict[str, Any]] = []

            # Decide emission order:
            # - On QUESTION replies or when no tool call is present: speak FIRST so answer starts playing immediately.
            # - On normal tool actions: emit function_call FIRST so Playwright executes immediately with 0 ms TTS lag!
            # Speak aloud on: QUESTION replies, terminate summaries, zero-tool replies, opening,
            # and mid-task updates. Skip slow TTS synthesis on routine silent intermediate clicks so
            # multi-step workflows run ~2x faster with zero audio-overlap clutter.
            should_speak = bool(content) and (
                priority_speech
                or bool(self.ledger.pending_question)
                or not calls
                or any(c["name"] in TERMINATE_TOOLS for c in calls)
                or reason.startswith("opening")
                or reason.startswith("midtask_")
            )
            # Keep routine narration concise so audio drains quickly; keep full text for questions & final answers
            spoken_text = content
            if should_speak and not (priority_speech or self.ledger.pending_question or not calls):
                # Limit routine mid-task narration to first sentence (~120 chars)
                m = re.match(r"^(.{1,120}?[.!?。！？])(?:\s|$)", content)
                if m:
                    spoken_text = m.group(1).strip()
                elif len(content) > 120:
                    spoken_text = content[:117].rstrip() + "..."

            async def emit_calls() -> None:
                for c in calls:
                    # Polite full-duplex finish: if any audio/speech is actively playing in the room
                    # right as we're about to terminate the session, wait briefly (<=8s) for it to finish
                    # so we never cut off an ongoing utterance or ambient speech clip mid-sentence.
                    if c["name"] in TERMINATE_TOOLS and self._vad_speaking:
                        wait_deadline = time.monotonic() + 8.0
                        while self._vad_speaking and time.monotonic() < wait_deadline and not self._closed:
                            await asyncio.sleep(0.10)
                    fc_item_id = self._next_item_id("fc")
                    self._open_calls[c["id"]] = {
                        "name": c["name"],
                        "arguments": c["arguments"],
                        "placeholder": None,
                    }
                    if c["name"] not in TERMINATE_TOOLS:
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

            if priority_speech or self.ledger.pending_question or not calls:
                if should_speak:
                    msg_id = await self._emit_spoken_message(rid, spoken_text, assistant_msg)
                    output_items.append({"id": msg_id})
                    if self.ledger.pending_question:
                        self.ledger.mark_question_answered(spoken_text)
                await emit_calls()
            else:
                await emit_calls()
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
        self._last_spoken = text
        pcm = await self.tts.synthesize(text, self.language)
        dur_ms = int(round((len(pcm) // 2) * 1000 / SAMPLE_RATE_OUT)) if pcm else 0
        self._out_items[msg_id] = {"text": text, "duration_ms": dur_ms, "message_ref": assistant_msg}

        await self._send({
            "type": "response.output_item.added",
            "response_id": rid,
            "item": {"id": msg_id, "type": "message"},
        })
        # Stream PCM in 200 ms chunks (9600 bytes at 24 kHz PCM16)
        chunk_bytes = (SAMPLE_RATE_OUT // 5) * 2
        for off in range(0, len(pcm), chunk_bytes):
            chunk = pcm[off : off + chunk_bytes]
            await self._send({
                "type": "response.output_audio.delta",
                "response_id": rid,
                "item_id": msg_id,
                "delta": base64.b64encode(chunk).decode("ascii"),
            })
        await self._send({
            "type": "response.output_audio_transcript.delta",
            "response_id": rid,
            "item_id": msg_id,
            "delta": text,
        })
        await self._send({
            "type": "response.output_audio.done",
            "response_id": rid,
            "item_id": msg_id,
        })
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
    """Multi-session OpenAI-Realtime WebSocket server wrapping Glide Synthesis."""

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
            auth = request.headers.get("Authorization", "")
            if auth != f"Bearer {self.api_key}":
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
    """Minimal reader for glide.conf `[keys]` and `[providers.*]` sections."""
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
    parser.add_argument("--conf", required=True, help="Path to glide.conf with provider credentials")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28765)
    parser.add_argument("--model-name", default="glide-synthesis-duplex")
    parser.add_argument("--api-key-env", default="DUPLEXCUA_MODEL_API_KEY")
    parser.add_argument("--planner-provider", default="openai")
    parser.add_argument("--planner-model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--planner-reasoning", default="medium")
    parser.add_argument("--fallback-provider", default="openai")
    parser.add_argument("--fallback-model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--gate-provider", default="openai")
    parser.add_argument("--gate-model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--asr-backend", default="whisper", choices=("whisper", "qwen3", "parakeet"))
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

    keys, providers = load_glide_conf(args.conf)
    planner_extra = {"reasoning_effort": args.planner_reasoning} if args.planner_reasoning else {}
    primary = _make_endpoint(args.planner_provider, args.planner_model, keys, providers, planner_extra)
    fallback = _make_endpoint(args.fallback_provider, args.fallback_model, keys, providers, planner_extra)
    gate_ep = _make_endpoint(args.gate_provider, args.gate_model, keys, providers, {"reasoning_effort": "none"})

    planner_llm = OpenAIChatClient(primary, fallback)
    gate_llm = OpenAIChatClient(gate_ep)
    if args.asr_backend == "qwen3":
        asr: Any = Qwen3ASR(args.asr_model, device=args.asr_device)
    elif args.asr_backend == "parakeet":
        asr = ParakeetASR(args.asr_model)
    else:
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
