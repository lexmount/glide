"""Streaming speech recognition with Doubao realtime ASR (JSON events over
WebSocket). Audio is sent while the key is held, partial text comes back
as you speak, and the final text arrives right after release."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid

import websockets

from . import config


def _ev(type_: str, **fields) -> str:
    return json.dumps({"type": type_, "event_id": str(uuid.uuid4()), **fields})


class Utterance:
    def __init__(self, cfg: dict, on_partial):
        self.cfg = cfg["asr"]
        self.on_partial = on_partial
        self.ws = None
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.final_parts: list[str] = []
        self.partial = ""
        self.task: asyncio.Task | None = None
        self.error: str | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    def feed(self, pcm: bytes) -> None:
        self.queue.put_nowait(pcm)

    async def finish(self) -> str:
        # Trailing silence: the service drops the last word of a clip that
        # ends on its final syllable.
        self.queue.put_nowait(b"\x00\x00" * 8000)
        self.queue.put_nowait(None)
        if self.task:
            try:
                async with asyncio.timeout(8):
                    await self.task
            except TimeoutError:
                self.error = "speech recognition timed out"
        text = "".join(self.final_parts).strip() or self.partial.strip()
        return text

    async def _run(self) -> None:
        headers = {"X-Api-App-Key": config.secret(self.cfg["app_id_key"]) or "",
                   "X-Api-Access-Key": config.secret(self.cfg["token_key"]) or ""}
        try:
            async with websockets.connect(self.cfg["url"], additional_headers=headers, open_timeout=8,
                                          proxy=None) as ws:
                await ws.send(_ev("session.create", session={
                    "type": "transcription",
                    "audio": {"input": {"format": {"type": "pcm", "rate": 16000},
                                        "transcription": {"model": self.cfg["model"], "delay": "low"},
                                        "turn_detection": None}},
                }))
                first = json.loads(await ws.recv())
                if first.get("type") != "session.created":
                    self.error = f"asr: {first.get('type')} {first.get('error')}"
                    return
                reader = asyncio.create_task(self._read(ws))
                while (chunk := await self.queue.get()) is not None:
                    await ws.send(_ev("input_audio_buffer.append", audio=base64.b64encode(chunk).decode()))
                await ws.send(_ev("input_audio_buffer.commit"))
                await ws.send(_ev("session.close"))
                await reader
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the loop
            self.error = f"asr: {type(exc).__name__}: {exc}"[:200]

    async def _read(self, ws) -> None:
        async for raw in ws:
            ev = json.loads(raw)
            kind = ev.get("type", "")
            if kind.endswith("input_audio_transcription.partial") or kind.endswith("transcription.delta"):
                self.partial = ev.get("partial_transcript") or ev.get("transcript") or (self.partial + ev.get("delta", ""))
                self.on_partial(("".join(self.final_parts) + self.partial).strip())
            elif kind.endswith("input_audio_transcription.completed"):
                self.final_parts.append(ev.get("transcript") or "")
                self.partial = ""
                self.on_partial("".join(self.final_parts).strip())
            elif kind in ("error", "session.failed"):
                self.error = f"asr: {kind} {ev.get('error')}"[:200]
            elif kind == "session.closed":
                return
