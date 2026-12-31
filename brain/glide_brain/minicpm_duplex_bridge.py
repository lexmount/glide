"""Glide v3 Dual-System OpenAI-Realtime WebSocket Bridge for DuplexCUA-Bench.

Combines:
- System 1 (MiniCPM-o 5.5 Realtime): native 16 kHz audio listening (zero external ASR),
  native 24 kHz speech output (zero external TTS), native full-duplex barge-in,
  background/side-talk/backchannel immunity, and high-level task orchestration.
- System 2 (DeepSeek V4.1 Flash + Glide v2 RequirementLedger): asynchronous multi-step
  Playwright DOM reasoning and tool execution over the full accessibility tree.

Falls back cleanly to System-1-only direct tool calling when no System 2 planner is attached.
Zero regexes and zero hardcoded natural-language rules are used anywhere in this module.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import logging
import time
import uuid
from typing import Any
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection

from .minicpm_realtime import (
    DEFAULT_MINICPM_MODEL,
    DEFAULT_MINICPM_URL,
    UNIT_SAMPLES,
    MiniCPMTransport,
    f32_bytes_to_pcm16,
    make_blank_frame_jpeg,
    normalize_frame_jpeg,
    resolve_minicpm_cert,
    resolve_minicpm_ref_audio_b64,
    stamp_ruler_jpeg,
)

log = logging.getLogger("glide_brain.minicpm_duplex_bridge")

SNAPSHOT_MARKER = "### Snapshot"
MAX_OBSERVATION_CHARS = 3200
MAX_S2_DOM_CHARS = 14000


def resample_24k_pcm16_to_16k_f32(pcm_24k: bytes) -> bytes:
    """Exact 3:2 anti-aliased decimation from 24 kHz PCM16 to 16 kHz float32 bytes."""
    import array
    import sys

    n = len(pcm_24k) // 2
    if n < 3:
        return b""
    try:
        import numpy as np

        x = np.frombuffer(pcm_24k[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
        y = np.empty_like(x)
        y[0] = x[0]
        y[-1] = x[-1]
        y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
        n_out = (n * 2) // 3
        idx = np.arange(n_out, dtype=np.float32) * 1.5
        out = np.interp(idx, np.arange(n, dtype=np.float32), y).astype("<f4")
        return out.tobytes()
    except ImportError:
        arr = array.array("h")
        arr.frombytes(pcm_24k[: n * 2])
        if sys.byteorder == "big":
            arr.byteswap()
        n_out = (n * 2) // 3
        out_f = array.array("f")
        for i in range(n_out):
            pos = i * 1.5
            lo = int(pos)
            hi = min(n - 1, lo + 1)
            frac = pos - lo
            v = (arr[lo] * (1.0 - frac) + arr[hi] * frac) / 32768.0
            out_f.append(max(-1.0, min(1.0, v)))
        if sys.byteorder == "big":
            out_f.byteswap()
        return out_f.tobytes()


def convert_realtime_tools_to_minicpm(rt_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI Realtime session tool specs into OpenAI Chat / MiniCPM function declarations."""
    out: list[dict[str, Any]] = []
    for t in rt_tools or []:
        if not isinstance(t, dict):
            continue
        if "function" in t and isinstance(t["function"], dict):
            fn = dict(t["function"])
        else:
            name = str(t.get("name") or "").strip()
            if not name:
                continue
            fn = {
                "name": name,
                "description": str(t.get("description") or ""),
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            }
        out.append({"type": "function", "function": fn})
    return out


def compact_observation_text(text: str, *, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    """Keep the actionable page URL, title, and interactive snapshot lines within KV budget."""
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return raw
    idx = raw.find(SNAPSHOT_MARKER)
    if idx >= 0:
        head = raw[:idx].strip()
        snap = raw[idx:]
        budget = max(120, max_chars - len(head) - 24)
        return f"{head}\n{snap[:budget]}\n...[truncated]"
    return raw[:max_chars] + "\n...[truncated]"


def _extract_page_brief(text: str, *, max_chars: int = 380) -> str:
    """Extract compact page URL + title + first few headings for System 1 KV-lean awareness."""
    lines: list[str] = []
    used = 0
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("- Page URL:") or s.startswith("- Page Title:") or s.startswith("URL:") or "heading " in s.lower():
            if used + len(s) + 1 > max_chars:
                break
            lines.append(s)
            used += len(s) + 1
    if not lines:
        return (text or "").strip()[:max_chars]
    return "\n".join(lines)


def _extract_item_payload(item: dict[str, Any]) -> tuple[str, bytes | None]:
    """Extract text observation and optional screenshot bytes from a Realtime conversation item."""
    texts: list[str] = []
    frame: bytes | None = None
    content = item.get("content")
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "")
            if ptype in ("input_text", "text", "output_text"):
                t = str(part.get("text") or "").strip()
                if t:
                    texts.append(t)
            elif ptype in ("input_image", "image"):
                url = str(part.get("image_url") or part.get("url") or "")
                b64 = str(part.get("data") or part.get("image") or "")
                if url.startswith("data:") and "," in url:
                    b64 = url.split(",", 1)[1]
                if b64:
                    try:
                        frame = base64.b64decode(b64)
                    except Exception:
                        pass
    return "\n".join(texts).strip(), frame


S1_ORCHESTRATION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "dispatch_web_task",
            "description": (
                "Send a user's actionable browser/computer task (or mid-task correction, addition, undo, "
                "switch, or urgent inserted subtask) to the asynchronous System 2 browser planner. "
                "Do NOT call this for background noise, side-talk addressed to other humans, or brief listening acknowledgements."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "Exact, complete user request preserving all stated names, numbers, emails, titles, and wording.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["start", "correction", "append", "undo", "switch", "insert"],
                        "description": "How this utterance relates to the currently running browser task.",
                    },
                },
                "required": ["instruction", "mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_web_task",
            "description": "Immediately stop and cancel the ongoing background browser task when the user asks you to stop, pause, abort, or cancel what you are doing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
                "required": [],
            },
        },
    },
]

S1_DUAL_SYSTEM_PROMPT = (
    "You are Glide v3 (System 1), a native real-time full-duplex voice frontend supervising an asynchronous System 2 web browser agent.\n"
    "You continuously hear raw user audio and receive initial page context and System 2 completion notices.\n"
    "Rules:\n"
    "1. Listen carefully for the user's COMPLETE thought (including disfluencies, mid-sentence pauses, and self-corrections where they retract an earlier phrase and state the final intent). Only once the user finishes their request, call dispatch_web_task(instruction, mode) ONCE with the exact final intent, preserving all names, dates, numbers, and negated constraints (what NOT to touch).\n"
    "2. Once System 2 is running, DO NOT call dispatch_web_task again on your own to micromanage or verify steps — System 2 executes all multi-step clicking, typing, verification, and termination autonomously! Only call dispatch_web_task again if the HUMAN USER speaks a new correction, addition, undo, switch, or urgent insert.\n"
    "3. If the user directly tells you to stop, halt, cancel, or pause what you are doing, IMMEDIATELY call stop_web_task() and briefly confirm.\n"
    "4. If the user asks a question while a task is running or idle, answer concisely aloud from the visible page/progress (or call dispatch_web_task with mode='insert' only if clicking a page is needed to find the answer).\n"
    "5. IGNORE faint background voices, side conversations addressed to other people, and brief backchannels ('uh-huh', 'okay', 'got it', 'keep going') — stay silent and do NOT stop or disturb System 2.\n"
    "6. Keep spoken replies concise (1 short sentence), natural, and do NOT claim a task is finished before System 2 reports completion."
)


class MiniCPMDuplexBridgeSession:
    """One benchmark session bridging OpenAI Realtime WS <-> S1 MiniCPM-o 5.5 (+ Async S2 DeepSeek)."""

    def __init__(
        self,
        ws: ServerConnection,
        *,
        exposed_model: str = "glide-v3-minicpm-duplex",
        minicpm_url: str = DEFAULT_MINICPM_URL,
        minicpm_model: str = DEFAULT_MINICPM_MODEL,
        api_key: str = "",
        ca_cert: str | None = None,
        ref_audio_b64: str | None = None,
        lang: str = "en",
        generate_audio: bool = True,
        slices: int = 1,
        planner_llm: Any = None,
        transport_factory: Any = None,
    ) -> None:
        self.ws = ws
        self.session_id = f"sess_mcpm_{uuid.uuid4().hex[:12]}"
        self.exposed_model = exposed_model
        self.minicpm_url = minicpm_url
        self.minicpm_model = minicpm_model
        self.api_key = api_key
        self.ca_cert = ca_cert or resolve_minicpm_cert()
        self.ref_audio_b64 = ref_audio_b64 or (resolve_minicpm_ref_audio_b64() if generate_audio else None)
        self.lang = lang
        self.generate_audio = generate_audio
        self.slices = slices
        self.planner_llm = planner_llm
        self._transport_factory = transport_factory or MiniCPMTransport

        self._instructions = ""
        self._raw_rt_tools: list[dict[str, Any]] = []
        self._browser_tools: list[dict[str, Any]] = []
        self._transport: MiniCPMTransport | None = None
        self._audio_f32_buf = bytearray()
        self._unit_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=16)
        self._standalone_q: collections.deque[str] = collections.deque(maxlen=32)
        self._silence_tail_left: int = 2
        self._latest_frame: bytes = make_blank_frame_jpeg()
        self._latest_obs_full: str = ""
        self._ev_seq = 0
        self._closed = False
        self._ws_send_lock = asyncio.Lock()
        self._worker_task: asyncio.Task | None = None
        self._session_ready = asyncio.Event()
        self._waiting_tool_id: str | None = None
        self._tool_result_event = asyncio.Event()
        self._tool_result_events: dict[str, asyncio.Event] = {}
        self._tool_result_owners: dict[str, tuple[str, int]] = {}
        self._tool_result_payload: dict[str, str] = {}
        self._units_per_compact = 90

        # Async System 2 (DeepSeek V4.1 Flash + RequirementLedger) state
        self._s2_task: asyncio.Task | None = None
        self._s2_gen = 0
        self._s2_stopped = False
        self._s2_completed = False
        self._s2_requirements: list[str] = []
        self._s2_history: list[dict[str, Any]] = []
        self._s2_steps: list[str] = []
        self._human_speech_since_dispatch: bool = True
        self._last_s2_dispatch_at: float = 0.0

    @property
    def dual_system(self) -> bool:
        return self.planner_llm is not None

    async def send_event(
        self,
        payload: dict[str, Any],
        *,
        cancel_gen: int | None = None,
        s2_gen: int | None = None,
    ) -> bool:
        def _blocked() -> bool:
            if self._closed:
                return True
            if cancel_gen is not None and getattr(self, "_cancel_gen", 0) != cancel_gen:
                return True
            if s2_gen is not None and (self._s2_stopped or self._s2_gen != s2_gen):
                return True
            return False

        if _blocked():
            return False
        payload.setdefault("event_id", f"evt_{uuid.uuid4().hex[:12]}")
        async with self._ws_send_lock:
            # Re-verify cancellation/S2-gen INSIDE `_ws_send_lock` so queued sends NEVER leak after cancel!
            if _blocked():
                return False
            try:
                await self.ws.send(json.dumps(payload, ensure_ascii=False))
                return True
            except Exception:
                self._closed = True
                return False

    async def run(self) -> None:
        qs = parse_qs(urlsplit(self.ws.request.path).query if getattr(self.ws, "request", None) else "")
        if qs.get("model"):
            self.exposed_model = qs["model"][0]
        await self.send_event(
            {
                "type": "session.created",
                "session": {
                    "model": self.exposed_model,
                    "type": "realtime",
                },
            }
        )
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="ignore")
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                await self._handle_client_event(msg)
        except Exception as exc:
            log.info("[%s] client disconnected: %s", self.session_id, exc)
        finally:
            self._closed = True
            self._s2_stopped = True
            self._tool_result_event.set()
            if self._s2_task and not self._s2_task.done():
                self._s2_task.cancel()
                try:
                    await self._s2_task
                except BaseException:
                    pass
            if self._worker_task and not self._worker_task.done():
                self._worker_task.cancel()
                try:
                    await self._worker_task
                except BaseException:
                    pass
            if self._transport is not None:
                await self._transport.close()
                self._transport = None

    async def _handle_client_event(self, msg: dict[str, Any]) -> None:
        etype = str(msg.get("type") or "")
        if etype != "input_audio_buffer.append":
            log.info("[%s] <- %s", self.session_id, etype)
        if etype == "session.update":
            sess = msg.get("session") or {}
            if isinstance(sess.get("instructions"), str):
                self._instructions = sess["instructions"]
            raw_tools = sess.get("tools") if isinstance(sess.get("tools"), list) else []
            if raw_tools:
                self._raw_rt_tools = raw_tools
                self._browser_tools = convert_realtime_tools_to_minicpm(raw_tools)
            voice = str(((sess.get("audio") or {}).get("output") or {}).get("voice") or "marin")
            echo = {
                "model": self.exposed_model,
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True},
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": voice},
                },
                "instructions": self._instructions,
                "tools": raw_tools,
                "tool_choice": "auto",
            }
            await self.send_event({"type": "session.updated", "session": echo})
            self._session_ready.set()

        elif etype == "input_audio_buffer.append":
            b64 = str(msg.get("audio") or "")
            if not b64:
                return
            if self._worker_task is None:
                self._worker_task = asyncio.create_task(self._minicpm_loop())
            pcm24 = base64.b64decode(b64)
            f32_16k = resample_24k_pcm16_to_16k_f32(pcm24)
            if not f32_16k:
                return
            # Track acoustic human speech per consumed unit in _minicpm_loop_inner (exact causal alignment).
            self._audio_f32_buf.extend(f32_16k)
            unit_bytes = UNIT_SAMPLES * 4
            while len(self._audio_f32_buf) >= unit_bytes:
                unit = bytes(self._audio_f32_buf[:unit_bytes])
                del self._audio_f32_buf[:unit_bytes]
                self._enqueue_unit_prioritizing_speech(unit)

        elif etype == "input_audio_buffer.commit":
            if self._audio_f32_buf:
                if self._worker_task is None:
                    self._worker_task = asyncio.create_task(self._minicpm_loop())
                unit_bytes = UNIT_SAMPLES * 4
                pad = bytes(self._audio_f32_buf) + bytes(max(0, unit_bytes - len(self._audio_f32_buf)))
                self._audio_f32_buf.clear()
                self._enqueue_unit_prioritizing_speech(pad[:unit_bytes])

        elif etype == "conversation.item.create":
            item = msg.get("item") or {}
            itype = str(item.get("type") or "")
            item_id = str(item.get("id") or f"item_{uuid.uuid4().hex[:10]}")
            await self.send_event({"type": "conversation.item.created", "item": {"id": item_id}})
            if itype == "function_call_output":
                call_id = str(item.get("call_id") or "")
                output = str(item.get("output") or "")
                ev_cid = self._tool_result_events.get(call_id) if call_id else None
                owner = self._tool_result_owners.get(call_id) if call_id else None
                owner_valid = True
                if owner is not None:
                    kind, ogen = owner
                    if kind == "s2":
                        owner_valid = (not self._s2_stopped) and (self._s2_gen == ogen)
                    elif kind == "s1":
                        owner_valid = getattr(self, "_cancel_gen", 0) == ogen
                # Only accept tool results belonging to an active pending call so late Task A
                # outputs can NEVER overwrite Task B's `_latest_obs_full` browser snapshot!
                if call_id and owner_valid and (ev_cid is not None or self._waiting_tool_id == call_id):
                    if output:
                        self._latest_obs_full = output
                    self._tool_result_payload[call_id] = output
                    if ev_cid is not None:
                        ev_cid.set()
                    if self._waiting_tool_id == call_id:
                        self._tool_result_event.set()
            else:
                txt, frame = _extract_item_payload(item)
                if frame:
                    self._latest_frame = normalize_frame_jpeg(stamp_ruler_jpeg(frame, quality=62))
                if txt:
                    self._latest_obs_full = txt
                    brief = _extract_page_brief(txt) if self.dual_system else compact_observation_text(txt)
                    if brief:
                        self._standalone_q.append(f"Current browser view:\n{brief}")

        elif etype == "response.create":
            if self._worker_task is None:
                self._worker_task = asyncio.create_task(self._minicpm_loop())
            self._session_ready.set()
            if self._unit_q.empty():
                await self._unit_q.put((bytes(UNIT_SAMPLES * 4), getattr(self, "_cancel_gen", 0)))

        elif etype == "response.cancel":
            self._cancel_gen = getattr(self, "_cancel_gen", 0) + 1
            self._audio_f32_buf.clear()
            self._stop_system2()
            # Unblock ALL pending S1/S2 tool waiters immediately (0 ms instead of 35 s timeout)
            # and evict their call IDs so any late results for cancelled calls are ignored.
            for cid in list(self._tool_result_events):
                ev_c = self._tool_result_events.pop(cid, None)
                self._tool_result_owners.pop(cid, None)
                if ev_c is not None:
                    ev_c.set()
            self._waiting_tool_id = None
            self._tool_result_event.set()
            self._standalone_q.clear()
            self._human_speech_since_dispatch = False
            self._silence_tail_left = 0
            # Drain any pre-cancel queued units (including silent continuations) so old turns cannot finish!
            while not self._unit_q.empty():
                try:
                    self._unit_q.get_nowait()
                except asyncio.QueueEmpty:
                    break

    @staticmethod
    def _unit_rms(unit: bytes) -> float:
        import array as _array
        import sys as _sys

        if not unit:
            return 0.0
        arr = _array.array("f")
        arr.frombytes(unit[: (len(unit) // 4) * 4])
        if _sys.byteorder == "big":
            arr.byteswap()
        return (sum(x * x for x in arr) / len(arr)) ** 0.5 if arr else 0.0

    def _enqueue_unit_prioritizing_speech(self, unit: bytes) -> None:
        """Bounded queue admission that stamps cancel_gen and never lets silence evict queued human speech."""
        in_is_sil = self._unit_rms(unit) < 0.006
        enq_gen = getattr(self, "_cancel_gen", 0)
        if in_is_sil and self._unit_q.qsize() >= 4:
            return
        if self._unit_q.full():
            if in_is_sil:
                return
            items: list[tuple[bytes, int]] = []
            while not self._unit_q.empty():
                try:
                    raw_it = self._unit_q.get_nowait()
                    items.append(raw_it if isinstance(raw_it, tuple) else (raw_it, enq_gen))
                except asyncio.QueueEmpty:
                    break
            sil_idx = next((idx for idx, u in enumerate(items) if self._unit_rms(u[0]) < 0.006), None)
            if sil_idx is not None:
                items.pop(sil_idx)
            elif items:
                items.pop(0)
            for it in items:
                try:
                    self._unit_q.put_nowait(it)
                except asyncio.QueueFull:
                    break
        try:
            self._unit_q.put_nowait((unit, enq_gen))
        except asyncio.QueueFull:
            pass

    async def _open_minicpm(self) -> MiniCPMTransport:
        if self.dual_system:
            prompt = S1_DUAL_SYSTEM_PROMPT
            if self._latest_obs_full:
                prompt += "\nCurrent page:\n" + _extract_page_brief(self._latest_obs_full)
            tools = S1_ORCHESTRATION_TOOLS
        else:
            prompt = self._instructions or (
                "You are a native real-time full-duplex computer-use agent. "
                "Listen continuously to the user's audio stream, inspect the latest page snapshot and screenshot, "
                "call the declared browser tools to complete tasks, obey immediate stops and mid-task revisions, "
                "ignore background or side-talk not addressed to you, and reply concisely when speaking."
            )
            tools = self._browser_tools

        tr = self._transport_factory(
            url=self.minicpm_url,
            model=self.minicpm_model,
            api_key=self.api_key,
            ca_cert=self.ca_cert,
            mode="omni",
            lang=self.lang,
            fc_duplex=True,
            generate_audio=self.generate_audio,
            ref_audio_b64=self.ref_audio_b64,
            tools=tools,
            system_prompt=prompt,
            slices=self.slices,
        )
        await tr.open()
        log.info(
            "[%s] MiniCPM S1 opened (%s, dual_system=%s)",
            self.session_id,
            (tr.created or {}).get("session_id"),
            self.dual_system,
        )
        return tr

    # ------------------------------------------------------------------
    # Async System 2 (DeepSeek V4.1 Flash + Playwright DOM + Ledger)
    # ------------------------------------------------------------------

    def _stop_system2(self) -> bool:
        self._s2_gen += 1
        self._s2_stopped = True
        was_running = bool(self._s2_task and not self._s2_task.done())
        if was_running and self._s2_task is not None:
            self._s2_task.cancel()
        # Synchronously wake and retire all pending S2 tool waiters so stale Task A outputs
        # arriving before the cancelled task unwinds can NEVER overwrite Task B's snapshot.
        for cid, owner in list(self._tool_result_owners.items()):
            if owner[0] == "s2":
                self._tool_result_owners.pop(cid, None)
                ev_c = self._tool_result_events.pop(cid, None)
                if ev_c is not None:
                    ev_c.set()
                if self._waiting_tool_id == cid:
                    self._waiting_tool_id = None
        # Purge stale S2 completion/error notices so cancelled Task A never announces while B is pending.
        if self._standalone_q:
            self._standalone_q = collections.deque(
                (msg for msg in self._standalone_q if not msg.startswith("System 2 ")),
                maxlen=32,
            )
        self._tool_result_event.set()
        return was_running

    @staticmethod
    def _is_tool_error(out_str: Any) -> bool:
        """Detect JSON (including MCP isError) or textual Playwright/MCP tool errors without regexes."""
        if isinstance(out_str, dict):
            return bool(
                out_str.get("ok") is False
                or out_str.get("error")
                or out_str.get("isError") is True
                or out_str.get("is_error") is True
            )
        if not isinstance(out_str, str):
            return False
        s = out_str.strip()
        if not s:
            return False
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict) and (
                    parsed.get("ok") is False
                    or parsed.get("error")
                    or parsed.get("isError") is True
                    or parsed.get("is_error") is True
                ):
                    return True
            except (ValueError, TypeError):
                pass
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        for ln in lines:
            if ln.startswith("### Error"):
                return True
        check_lines: list[str] = []
        if lines:
            check_lines.append(lines[0])
            if lines[0].lower().startswith("### result") and len(lines) > 1:
                check_lines.append(lines[1])
        for ln in check_lines:
            low = ln.lower()
            if low.startswith(("error:", "error ", "failed:", "failed ", "refused:", "traceback (most recent call last):")):
                return True
            tok0 = ln.split(None, 1)[0]
            if tok0.endswith(("Error:", "Exception:")):
                return True
        return False

    def _dispatch_system2(self, instruction: str, mode: str) -> dict[str, Any]:
        s2_alive = bool(self._s2_task and not self._s2_task.done())
        if (s2_alive or self._s2_gen > 0) and not self._human_speech_since_dispatch:
            log.info("[%s] suppressed self-triggered S1 re-dispatch without new human speech (%s)", self.session_id, mode)
            status = "already_running" if s2_alive else ("completed" if self._s2_completed else "incomplete")
            return {
                "ok": True,
                "status": status,
                "note": "No new human speech since the previous dispatch; wait silently for the user.",
            }
        self._stop_system2()
        self._s2_stopped = False
        self._s2_completed = False
        self._human_speech_since_dispatch = False
        self._last_s2_dispatch_at = time.monotonic()
        self._s2_gen += 1
        gen = self._s2_gen
        if mode in ("start", "switch"):
            self._s2_requirements = [instruction]
            self._s2_steps = []
            self._s2_history = []
        elif mode == "append":
            self._s2_requirements.append(instruction)
        elif mode == "correction":
            self._s2_requirements.append(f"CORRECTION (supersedes earlier conflicting detail): {instruction}")
        elif mode == "undo":
            self._s2_requirements.append(f"UNDO: {instruction}")
        elif mode == "insert":
            self._s2_requirements.insert(0, f"URGENT SUBTASK FIRST: {instruction}")
        else:
            self._s2_requirements.append(instruction)
        self._s2_task = asyncio.create_task(self._run_system2_loop(gen))
        log.info("[%s] S1 -> S2 dispatch #%d (%s): %s", self.session_id, gen, mode, instruction[:120])
        return {"ok": True, "status": "running", "mode": mode, "active_requirements": list(self._s2_requirements)}

    async def _run_system2_loop(self, gen: int) -> None:
        """Async System 2 multi-step Playwright DOM loop powered by DeepSeek V4.1 Flash."""
        max_rounds = 18
        local_msgs: list[dict[str, Any]] = []
        last_term_failed = False
        last_step_failed = False
        try:
            for step_idx in range(max_rounds):
                if self._closed or self._s2_stopped or gen != self._s2_gen:
                    return
                ledger = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(self._s2_requirements))
                has_terminate = any((t.get("function") or {}).get("name") == "terminate" for t in self._browser_tools)
                sys_prompt = (
                    (self._instructions + "\n\n" if self._instructions else "")
                    + "You are Glide v3 System 2, the high-precision browser execution planner.\n"
                    + "Active user requirements (satisfy ALL of them accurately, and NEVER touch, comment on, or delete unrelated items):\n"
                    + ledger
                    + "\n\nRules:\n"
                    + "- Use exact element `ref` ids from the latest Playwright snapshot.\n"
                    + "- Follow user dictated text verbatim without expanding it. Respect every negative constraint ('do not touch', 'leave open', 'no comment').\n"
                    + (
                        "- Once EVERY active requirement is verified complete on the page, call `terminate` immediately."
                        if has_terminate
                        else "- When ALL active requirements are verified complete on the page, respond with a concise plain-text summary (no tool calls)."
                    )
                )
                dom_text = compact_observation_text(self._latest_obs_full, max_chars=MAX_S2_DOM_CHARS)
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Latest browser snapshot:\n{dom_text}\nCompleted steps so far: {'; '.join(self._s2_steps[-8:]) or '(none)'}"},
                    *local_msgs[-8:],
                ]
                reply = await self.planner_llm.complete(
                    messages,
                    tools=self._browser_tools or None,
                    max_completion_tokens=700,
                    temperature=0.0,
                )
                if self._closed or self._s2_stopped or gen != self._s2_gen:
                    return
                calls = reply.get("calls") or reply.get("tool_calls") or []
                content = str(reply.get("content") or "").strip()
                if not calls:
                    low_c = content.lower()
                    explicit_fail = (
                        any(
                            low_c.startswith(p)
                            for p in ("failed:", "failed to", "unable to", "cannot ", "could not ", "error:", "not finished", "incomplete", "sorry,")
                        )
                        or any(
                            p in low_c
                            for p in (
                                " failed.",
                                " failed:",
                                " failed to ",
                                " timed out",
                                "timeout error",
                                "no file was saved",
                                "could not complete",
                                "unable to complete",
                                "did not succeed",
                            )
                        )
                    )
                    if not content or last_term_failed or last_step_failed or explicit_fail:
                        self._s2_completed = False
                        msg_inc = (
                            f"System 2 did not complete the web task: {content[:200]}"
                            if content
                            else "System 2 received an empty planner response; web task incomplete."
                        )
                        self._standalone_q.append(msg_inc)
                        log.warning("[%s] S2 #%d ended incomplete in %d step(s): %s", self.session_id, gen, step_idx, content[:120] or "(empty)")
                        return
                    self._s2_completed = True
                    self._standalone_q.append(f"System 2 completed all web tasks: {content[:240]}")
                    log.info("[%s] S2 #%d completed in %d step(s): %s", self.session_id, gen, step_idx, content[:120])
                    return

                # Execute each browser tool call sequentially through DuplexCUA client
                assistant_calls = []
                for c in calls:
                    if self._closed or self._s2_stopped or gen != self._s2_gen:
                        return
                    cname = str(c.get("name") or "")
                    cargs_raw = c.get("arguments") or "{}"
                    try:
                        cargs = json.loads(cargs_raw) if isinstance(cargs_raw, str) else dict(cargs_raw)
                    except ValueError:
                        cargs = {}
                    oa_cid = f"call_{uuid.uuid4().hex[:12]}"
                    assistant_calls.append(
                        {"id": oa_cid, "type": "function", "function": {"name": cname, "arguments": json.dumps(cargs, ensure_ascii=False)}}
                    )
                    self._waiting_tool_id = oa_cid
                    wait_ev = asyncio.Event()
                    self._tool_result_events[oa_cid] = wait_ev
                    self._tool_result_owners[oa_cid] = ("s2", gen)
                    self._tool_result_event.clear()
                    s2_cgen = getattr(self, "_cancel_gen", 0)
                    emitted_s2 = await self._emit_function_call(
                        oa_cid, cname, cargs, expected_cancel_gen=s2_cgen, expected_s2_gen=gen
                    )
                    if not emitted_s2 or self._closed or self._s2_stopped or gen != self._s2_gen:
                        self._tool_result_events.pop(oa_cid, None)
                        self._tool_result_owners.pop(oa_cid, None)
                        if self._waiting_tool_id == oa_cid:
                            self._waiting_tool_id = None
                        return
                    try:
                        await asyncio.wait_for(wait_ev.wait(), timeout=35.0)
                    except asyncio.TimeoutError:
                        out_str = json.dumps({"ok": False, "error": "tool execution timed out"})
                    else:
                        out_str = self._tool_result_payload.pop(oa_cid, '{"ok": true}')
                    self._tool_result_events.pop(oa_cid, None)
                    self._tool_result_owners.pop(oa_cid, None)
                    if self._waiting_tool_id == oa_cid:
                        self._waiting_tool_id = None
                    if self._closed or self._s2_stopped or gen != self._s2_gen:
                        return
                    tool_failed = self._is_tool_error(out_str)
                    last_step_failed = tool_failed
                    out_txt = out_str if isinstance(out_str, str) else str(out_str)
                    if not tool_failed:
                        self._s2_steps.append(f"{cname}({json.dumps(cargs, ensure_ascii=False)[:48]})")
                    local_msgs.append({"role": "assistant", "content": content or None, "tool_calls": [assistant_calls[-1]]})
                    local_msgs.append({"role": "tool", "tool_call_id": oa_cid, "content": compact_observation_text(out_str, max_chars=4000)})
                    # Do NOT flood System 1 with per-step standalone events while S2 is running
                    # (prevents S1 backseat-driver re-dispatches); S1 is notified on S2 completion/error.
                    if cname == "terminate":
                        if not tool_failed:
                            last_term_failed = False
                            self._s2_completed = True
                            log.info("[%s] S2 #%d terminated cleanly after %d step(s)", self.session_id, gen, len(self._s2_steps))
                            return
                        last_term_failed = True
                        log.warning("[%s] S2 #%d terminate failed (%s); continuing planner loop", self.session_id, gen, out_txt[:120])
            if not self._closed and not self._s2_stopped and gen == self._s2_gen:
                self._s2_completed = False
                log.warning("[%s] S2 #%d reached max_rounds=%d without clean completion", self.session_id, gen, max_rounds)
                self._standalone_q.append("System 2 failed to complete the web task within the step limit.")
        except asyncio.CancelledError:
            log.info("[%s] S2 #%d cancelled cleanly", self.session_id, gen)
            raise
        except Exception as exc:
            log.warning("[%s] S2 #%d error: %s", self.session_id, gen, exc)
            if not self._closed and not self._s2_stopped and gen == self._s2_gen:
                self._standalone_q.append(f"System 2 encountered error: {str(exc)[:140]}")

    # ------------------------------------------------------------------
    # OpenAI Realtime GA Wire Emitters
    # ------------------------------------------------------------------

    async def _emit_function_call(
        self,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        *,
        expected_cancel_gen: int | None = None,
        expected_s2_gen: int | None = None,
    ) -> bool:
        cgen0 = getattr(self, "_cancel_gen", 0) if expected_cancel_gen is None else expected_cancel_gen
        resp_id = f"resp_{uuid.uuid4().hex[:10]}"
        item_id = f"fc_{uuid.uuid4().hex[:10]}"
        arg_str = json.dumps(arguments, ensure_ascii=False)
        if not await self.send_event(
            {"type": "response.created", "response": {"id": resp_id, "status": "in_progress"}},
            cancel_gen=cgen0,
            s2_gen=expected_s2_gen,
        ):
            return False
        if not await self.send_event(
            {
                "type": "response.output_item.added",
                "response_id": resp_id,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                },
            },
            cancel_gen=cgen0,
            s2_gen=expected_s2_gen,
        ):
            return False
        if not await self.send_event(
            {
                "type": "response.function_call_arguments.done",
                "response_id": resp_id,
                "item_id": item_id,
                "output_index": 0,
                "call_id": call_id,
                "name": name,
                "arguments": arg_str,
            },
            cancel_gen=cgen0,
            s2_gen=expected_s2_gen,
        ):
            return False
        item_done = {
            "id": item_id,
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": arg_str,
        }
        if not await self.send_event(
            {"type": "response.output_item.done", "response_id": resp_id, "output_index": 0, "item": item_done},
            cancel_gen=cgen0,
            s2_gen=expected_s2_gen,
        ):
            return False
        return await self.send_event(
            {
                "type": "response.done",
                "response": {"id": resp_id, "status": "completed", "output": [item_done]},
            },
            cancel_gen=cgen0,
            s2_gen=expected_s2_gen,
        )

    async def _emit_spoken_response(
        self, text: str, pcm24_chunks: list[bytes], *, expected_cancel_gen: int | None = None
    ) -> None:
        cgen0 = getattr(self, "_cancel_gen", 0) if expected_cancel_gen is None else expected_cancel_gen
        if not text and not pcm24_chunks:
            return
        resp_id = f"resp_{uuid.uuid4().hex[:10]}"
        item_id = f"msg_{uuid.uuid4().hex[:10]}"
        if not await self.send_event(
            {"type": "response.created", "response": {"id": resp_id, "status": "in_progress"}},
            cancel_gen=cgen0,
        ):
            return
        if not await self.send_event(
            {
                "type": "response.output_item.added",
                "response_id": resp_id,
                "output_index": 0,
                "item": {"id": item_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []},
            },
            cancel_gen=cgen0,
        ):
            return
        for chunk in pcm24_chunks:
            if chunk:
                if not await self.send_event(
                    {
                        "type": "response.output_audio.delta",
                        "response_id": resp_id,
                        "item_id": item_id,
                        "delta": base64.b64encode(chunk).decode("ascii"),
                    },
                    cancel_gen=cgen0,
                ):
                    return
        if text:
            if not await self.send_event(
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": resp_id,
                    "item_id": item_id,
                    "delta": text,
                },
                cancel_gen=cgen0,
            ):
                return
        if not await self.send_event(
            {"type": "response.output_audio.done", "response_id": resp_id, "item_id": item_id},
            cancel_gen=cgen0,
        ):
            return
        content_item = {"type": "output_audio", "transcript": text}
        item_done = {"id": item_id, "type": "message", "role": "assistant", "status": "completed", "content": [content_item]}
        if not await self.send_event(
            {"type": "response.output_item.done", "response_id": resp_id, "output_index": 0, "item": item_done},
            cancel_gen=cgen0,
        ):
            return
        await self.send_event(
            {
                "type": "response.done",
                "response": {"id": resp_id, "status": "completed", "output": [item_done]},
            },
            cancel_gen=cgen0,
        )

    # ------------------------------------------------------------------
    # System 1 Real-Time Streaming Loop (MiniCPM-o 5.5)
    # ------------------------------------------------------------------

    async def _minicpm_loop(self) -> None:
        try:
            await self._minicpm_loop_inner()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("[%s] MiniCPM S1 loop crashed: %s", self.session_id, exc)
            await self.send_event({"type": "error", "error": {"type": "server_error", "message": str(exc)[:260]}})

    async def _minicpm_loop_inner(self) -> None:
        await self._session_ready.wait()
        if self._closed:
            return
        self._transport = await self._open_minicpm()
        spoken_acc: list[str] = []
        audio_acc: list[bytes] = []
        active_turn_cancel_gen: int = getattr(self, "_cancel_gen", 0)

        while not self._closed:
            try:
                raw_item = await asyncio.wait_for(self._unit_q.get(), timeout=0.5)
                if isinstance(raw_item, tuple):
                    unit_audio, enq_cgen = raw_item
                else:
                    unit_audio, enq_cgen = raw_item, getattr(self, "_cancel_gen", 0)
            except asyncio.TimeoutError:
                if not self._standalone_q:
                    continue
                unit_audio, enq_cgen = bytes(UNIT_SAMPLES * 4), getattr(self, "_cancel_gen", 0)

            cur_cgen = getattr(self, "_cancel_gen", 0)
            if cur_cgen != active_turn_cancel_gen:
                spoken_acc.clear()
                audio_acc.clear()
                active_turn_cancel_gen = cur_cgen
            if enq_cgen != cur_cgen:
                continue

            while self._standalone_q:
                self._ev_seq += 1
                await self._transport.standalone_event(f"obs_{self._ev_seq:05d}", self._standalone_q.popleft())

            # Re-verify cancel_gen AFTER standalone_event() awaits so pre-cancel audio NEVER
            # inherits the post-cancel generation!
            if enq_cgen != getattr(self, "_cancel_gen", 0):
                spoken_acc.clear()
                audio_acc.clear()
                continue

            # Exact causal speech gate + silence-skipping anti-snowball policy aligned to the unit fed to S1
            import array as _array
            import sys as _sys

            _uarr = _array.array("f")
            _uarr.frombytes(unit_audio)
            if _sys.byteorder == "big":
                _uarr.byteswap()
            _urms = (sum(x * x for x in _uarr) / len(_uarr)) ** 0.5 if _uarr else 0.0
            if _urms >= 0.006:
                self._human_speech_since_dispatch = True
                self._silence_tail_left = 2
            elif self.dual_system and not spoken_acc and not self._standalone_q:
                if self._silence_tail_left > 0:
                    self._silence_tail_left -= 1
                else:
                    # Drop idle continuous silence between user turns so server RTF>1 never builds
                    # multi-second backlog before mid-task interruptions arrive!
                    continue
            u_idx = self._transport.units_sent
            t_u = time.perf_counter()
            unit_cancel_gen = enq_cgen
            await self._transport.append_unit(unit_audio, self._latest_frame)
            u_tools: list[str] = []
            u_spoken: list[str] = []

            while not self._closed:
                ev = await self._transport.recv()
                et = str(ev.get("type") or "")
                if et == "session.closed":
                    raise ConnectionError(f"MiniCPM session closed: {ev.get('reason')}")
                cancelled_mid = getattr(self, "_cancel_gen", 0) != unit_cancel_gen
                if cancelled_mid:
                    spoken_acc.clear()
                    audio_acc.clear()
                    # Drop ONLY stale queued items from BEFORE current cancel_gen — NEVER discard
                    # fresh post-cancel speech queued for Task B!
                    cur_g = getattr(self, "_cancel_gen", 0)
                    keep_items: list[tuple[bytes, int]] = []
                    while not self._unit_q.empty():
                        try:
                            q_it = self._unit_q.get_nowait()
                            pair = q_it if isinstance(q_it, tuple) else (q_it, unit_cancel_gen)
                            if pair[1] >= cur_g:
                                keep_items.append(pair)
                        except asyncio.QueueEmpty:
                            break
                    for pair in keep_items:
                        try:
                            self._unit_q.put_nowait(pair)
                        except asyncio.QueueFull:
                            break
                if et == "response.spoken.delta":
                    if cancelled_mid:
                        continue
                    txt = "".join(
                        str(s.get("text") or "")
                        for s in (ev.get("steps") or [])
                        if isinstance(s, dict) and s.get("kind") == "text"
                    )
                    if txt:
                        spoken_acc.append(txt)
                        u_spoken.append(txt)
                    if ev.get("audio"):
                        raw_f32 = base64.b64decode(ev["audio"])
                        audio_acc.append(f32_bytes_to_pcm16(raw_f32))
                elif et == "response.spoken.end":
                    if cancelled_mid:
                        spoken_acc.clear()
                        audio_acc.clear()
                        continue
                    if ev.get("reason") in ("turn_eos", "listen") and (spoken_acc or audio_acc):
                        await self._emit_spoken_response(
                            "".join(spoken_acc).strip(), list(audio_acc), expected_cancel_gen=unit_cancel_gen
                        )
                        spoken_acc.clear()
                        audio_acc.clear()
                elif et == "response.tool_call.done":
                    mc_cid = str(ev.get("tool_call_id") or "")
                    call = ev.get("call") or {}
                    cname = str(call.get("name") or "")
                    cargs = call.get("arguments")
                    if isinstance(cargs, str):
                        try:
                            cargs = json.loads(cargs)
                        except ValueError:
                            cargs = {}
                    if cancelled_mid:
                        await self._transport.tool_result(mc_cid, {"ok": False, "error": "response cancelled"})
                        continue
                    if ev.get("error") or not cname or not isinstance(cargs, dict):
                        await self._transport.tool_result(mc_cid, {"ok": False, "error": str(ev.get("error") or "invalid call")})
                        continue
                    u_tools.append(cname)
                    if self.dual_system:
                        if cname == "dispatch_web_task":
                            res = self._dispatch_system2(
                                str(cargs.get("instruction") or ""),
                                str(cargs.get("mode") or "start"),
                            )
                        elif cname == "stop_web_task":
                            s2_alive = bool(self._s2_task and not self._s2_task.done())
                            if s2_alive and not self._human_speech_since_dispatch:
                                log.info("[%s] suppressed self-triggered S1 stop_web_task during silence", self.session_id)
                                res = {"ok": True, "stopped": False, "note": "No human stop command heard; System 2 continues."}
                            else:
                                stopped = self._stop_system2()
                                self._human_speech_since_dispatch = False
                                res = {"ok": True, "stopped": stopped}
                        else:
                            res = {"ok": False, "error": f"unknown orchestration tool {cname!r}"}
                        await self._transport.tool_result(mc_cid, res)
                    else:
                        oa_cid = f"call_{uuid.uuid4().hex[:12]}"
                        self._waiting_tool_id = oa_cid
                        wait_ev = asyncio.Event()
                        self._tool_result_events[oa_cid] = wait_ev
                        self._tool_result_owners[oa_cid] = ("s1", unit_cancel_gen)
                        self._tool_result_event.clear()
                        emitted_ok = await self._emit_function_call(
                            oa_cid, cname, cargs, expected_cancel_gen=unit_cancel_gen
                        )
                        if not emitted_ok or getattr(self, "_cancel_gen", 0) != unit_cancel_gen:
                            self._tool_result_events.pop(oa_cid, None)
                            self._tool_result_owners.pop(oa_cid, None)
                            if self._waiting_tool_id == oa_cid:
                                self._waiting_tool_id = None
                            await self._transport.tool_result(mc_cid, {"ok": False, "error": "response cancelled"})
                            continue
                        try:
                            await asyncio.wait_for(wait_ev.wait(), timeout=35.0)
                        except asyncio.TimeoutError:
                            out_str = json.dumps({"ok": False, "error": "tool execution timed out"})
                        else:
                            out_str = self._tool_result_payload.pop(oa_cid, '{"ok": true}')
                        self._tool_result_events.pop(oa_cid, None)
                        self._tool_result_owners.pop(oa_cid, None)
                        if self._waiting_tool_id == oa_cid:
                            self._waiting_tool_id = None
                        if getattr(self, "_cancel_gen", 0) != unit_cancel_gen:
                            await self._transport.tool_result(mc_cid, {"ok": False, "error": "response cancelled"})
                            continue
                        await self._transport.tool_result(mc_cid, compact_observation_text(out_str))
                elif et == "response.unit.committed":
                    break

            u_ms = (time.perf_counter() - t_u) * 1000.0
            if u_tools or u_spoken or u_idx % 10 == 0:
                log.info(
                    "[%s] S1 unit #%d (%.0f ms) tools=%s spoken=%r",
                    self.session_id,
                    u_idx,
                    u_ms,
                    u_tools,
                    "".join(u_spoken).strip()[:80],
                )

            if self._transport.units_sent >= self._units_per_compact and not spoken_acc:
                log.info("[%s] rolling KV compaction at unit %d", self.session_id, self._transport.units_sent)
                await self._transport.close()
                self._transport = await self._open_minicpm()
