"""Gemini Live (`BidiGenerateContent`) full-duplex WebSocket front for Glide.

Ported from Opensky (`app/gemini.js`) and MiniSkydive (`llm/realtime_bridge.py`)
and adapted to subclass Glide's `RealtimeFront`, so Glide supports BOTH:
- OpenAI Realtime (`gpt-realtime-2.1`) via `RealtimeFront`
- Google Gemini Live (`gemini-4-live`, `gemini-3.8-live`, `gemini-2.0-flash-live-001`)
  via `GeminiLiveFront`

Streams 16 kHz PCM16 audio + change-gated JPEG screen frames over one persistent
bidirectional WebSocket, handles server-side barge-in (`interrupted`), supports
`contextWindowCompression` + `sessionResumption`, and delegates multi-step or
high-precision work to Glide's `Precise` / `Reflex` / `VisionController` stack.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import websockets

from . import config
from .interruption import classify_utterance
from .realtime import INSTRUCTIONS, TOOLS, RealtimeFront

DEFAULT_GEMINI_WS = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)


def is_gemini_live(rt_cfg: dict) -> bool:
    model = str(rt_cfg.get("model") or "").lower()
    url = str(rt_cfg.get("url") or "").lower()
    proto = str(rt_cfg.get("protocol") or "").lower()
    return proto in ("gemini", "gemini_live", "gemini-live") or "bidigeneratecontent" in url or (
        "gemini" in model and "live" in model
    )


def _gemini_tool_declarations() -> list[dict]:
    decls = []
    for t in TOOLS:
        decls.append({
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        })
    return [{"functionDeclarations": decls}]


def _build_url(rt_cfg: dict, api_key: str) -> tuple[str, dict[str, str]]:
    raw = str(rt_cfg.get("url") or "").strip()
    ws_url = raw if raw.startswith(("ws://", "wss://")) and "/realtime" not in raw.lower() else DEFAULT_GEMINI_WS
    parsed = urlparse(ws_url)
    q = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if api_key and "key" not in q:
        q["key"] = api_key
    final = urlunparse(parsed._replace(query=urlencode(q)))
    headers = {"x-goog-api-key": api_key} if api_key else {}
    return final, headers


class GeminiLiveFront(RealtimeFront):
    """Full-duplex Gemini Live WebSocket frontend sharing Glide's driver & fast hands."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._resume_handle: str | None = None
        self._last_frame_sent = 0.0
        self._gemini_text = ""

    def feed(self, pcm16k: bytes) -> None:
        if self.closed or not self.listening or (self.speaking and not self.rt.get("barge_in", False)):
            return
        if self.ws is None:
            self.early = (self.early + [pcm16k])[-100:]
            return
        self.outbox.put_nowait(json.dumps({
            "realtimeInput": {
                "audio": {
                    "mimeType": "audio/pcm;rate=16000",
                    "data": base64.b64encode(pcm16k).decode("ascii"),
                }
            }
        }))

    def _put_obs(self, obs: dict, image: bool = True) -> None:
        self.obs_sig = self._sig(obs)
        self.obs_at = time.perf_counter()
        shot = obs.get("screenshot")
        if self.lexicon:
            self.lexicon.see(obs)
        self.obs, self.shot = obs, shot
        self.obs_n += 1
        if shot and image and self.ws is not None:
            now = time.perf_counter()
            if now - self._last_frame_sent >= 0.4:
                self._last_frame_sent = now
                self.outbox.put_nowait(json.dumps({
                    "realtimeInput": {
                        "video": {
                            "mimeType": "image/jpeg",
                            "data": shot["image"],
                        }
                    }
                }))

    def _output(self, call_id: str, result: str) -> None:
        if not call_id:
            return
        self.outbox.put_nowait(json.dumps({
            "toolResponse": {
                "functionResponses": [{
                    "id": call_id,
                    "name": "tool",
                    "response": {"result": result},
                }]
            }
        }, ensure_ascii=False))

    async def _run(self) -> None:
        key = config.secret(self.rt["key"]) or ""
        url, headers = _build_url(self.rt, key)
        model = str(self.rt.get("model") or "gemini-2.0-flash-live-001")
        if not model.startswith("models/"):
            model = "models/" + model
        while not self.closed:
            try:
                async with websockets.connect(
                    url, additional_headers=headers, open_timeout=15, ssl=config.tls(url), max_size=None
                ) as ws:
                    setup: dict = {
                        "model": model,
                        "generationConfig": {"responseModalities": ["TEXT"]},
                        "systemInstruction": {"parts": [{"text": INSTRUCTIONS}]},
                        "tools": _gemini_tool_declarations(),
                        "contextWindowCompression": {"slidingWindow": {}},
                    }
                    if self._resume_handle:
                        setup["sessionResumption"] = {"handle": self._resume_handle}
                    await ws.send(json.dumps({"setup": setup}, ensure_ascii=False))
                    await ws.recv()  # setupComplete
                    self.ws = ws
                    self.t_connected = time.perf_counter()
                    for chunk in self.early:
                        self.feed(chunk)
                    self.early = []
                    self.log(f"gemini_live: connected ({model})")
                    if not self.installed:
                        asyncio.create_task(self._load_apps())
                    sender = asyncio.create_task(self._send_loop(ws))
                    try:
                        async for raw in ws:
                            await self._on_gemini_event(json.loads(raw))
                    finally:
                        sender.cancel()
                        self.ws = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.log(f"gemini_live: {type(exc).__name__}: {str(exc)[:180]}")
            if not self.closed:
                await asyncio.sleep(1.0)

    async def _on_gemini_event(self, ev: dict) -> None:
        if res := ev.get("sessionResumptionUpdate"):
            if res.get("newHandle"):
                self._resume_handle = str(res["newHandle"])
        sc = ev.get("serverContent") or {}
        if sc.get("interrupted"):
            self._speech_started()
            return
        if it := (sc.get("inputTranscription") or {}).get("text"):
            verdict = classify_utterance(it, last_spoken=self.last_said)
            if verdict == "stop":
                await self.hands.status("stopped", self.halt(), self.steps)
                return
            if verdict != "ignore":
                self.said = it
                self.news += 1
        mt = sc.get("modelTurn") or {}
        for part in mt.get("parts") or []:
            if "text" in part:
                self._gemini_text += str(part["text"])
        if tc := ev.get("toolCall"):
            calls = []
            for fc in tc.get("functionCalls") or []:
                calls.append({
                    "call_id": fc.get("id") or f"fc-{int(time.time()*1000)}",
                    "name": fc.get("name") or "",
                    "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                })
            if calls:
                if self.exec_task and not self.exec_task.done():
                    self.exec_task.cancel()
                self.exec_task = asyncio.create_task(self._execute(calls, self._gemini_text))
                self._gemini_text = ""
        elif sc.get("turnComplete") and self._gemini_text.strip():
            txt, self._gemini_text = self._gemini_text.strip(), ""
            self.exec_task = asyncio.create_task(self._execute([], txt))
