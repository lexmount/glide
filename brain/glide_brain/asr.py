"""Streaming speech recognition with Doubao SeedASR 2.0 (bigmodel_async,
binary frames over WebSocket). Partial text comes back while you talk; when
the service hears a sentence end it re-recognizes that sentence with its
non-streaming model and marks it definite. Hotwords and recent context go in
the opening request.

Stream is one session. Utterance wraps it for push to talk; Listener keeps
one open all the time (always-listening mode) and starts a fresh session after
each sentence so the context stays current."""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import struct
import uuid
from collections.abc import Callable

import websockets

from . import config

REFUSED = "语音识别服务拒绝了请求：额度用完了，或同时用的人太多，或 key 无效。可以照常打字"


def refused(error: str | None) -> bool:
    """The service was reached and will not serve us, unlike a network that is down."""
    return bool(re.search(r"HTTP 4\d\d|quota", error or "", re.I))

_FULL_REQUEST, _AUDIO, _RESPONSE, _ERROR = 0b0001, 0b0010, 0b1001, 0b1111
_LAST = 0b0010
_JSON, _RAW, _GZIP = 0b0001, 0b0000, 0b0001


def _frame(kind: int, payload: bytes, flags: int = 0, ser: int = _JSON) -> bytes:
    body = gzip.compress(payload)
    return bytes([0x11, (kind << 4) | flags, (ser << 4) | _GZIP, 0]) + struct.pack(">I", len(body)) + body


def _parse(b: bytes) -> dict:
    kind, flags, comp = b[1] >> 4, b[1] & 0x0F, b[2] & 0x0F
    p = b[(b[0] & 0x0F) * 4:]
    if flags & 0b0001:  # sequence number present
        p = p[4:]
    if kind == _ERROR:
        code, n = struct.unpack(">II", p[:8])
        return {"error": f"{code} {p[8:8 + n].decode(errors='replace')[:160]}"}
    n = struct.unpack(">I", p[:4])[0]
    body = p[4:4 + n]
    if comp == _GZIP and body:
        body = gzip.decompress(body)
    out = json.loads(body) if body else {}
    out["_last"] = bool(flags & _LAST)
    return out


class Stream:
    def __init__(self, cfg: dict, corpus: dict | None, on_partial: Callable[[str], None],
                 on_final: Callable[[str], None]):
        self.cfg = cfg["asr"]
        self.corpus = corpus
        self.on_partial = on_partial
        self.on_final = on_final
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.task: asyncio.Task | None = None
        self.error: str | None = None
        self.partial = ""
        self._done_keys: set = set()
        self.ended_ms = 0  # where in the sound the last finished sentence ended

    def start(self) -> Stream:
        self.task = asyncio.create_task(self._run())
        return self

    def feed(self, pcm: bytes) -> None:
        self.queue.put_nowait(pcm)

    def end(self) -> None:
        self.queue.put_nowait(None)

    async def wait(self, timeout: float = 8) -> None:
        if self.task:
            try:
                async with asyncio.timeout(timeout):
                    await self.task
            except TimeoutError:
                self.error = self.error or "speech recognition timed out"
                self.task.cancel()

    def _request(self) -> bytes:
        req = {"user": {"uid": "glide"},
               "audio": {"format": "pcm", "codec": "raw", "rate": 16000, "bits": 16, "channel": 1},
               "request": {"model_name": "bigmodel", "enable_itn": True, "enable_punc": True,
                           "enable_nonstream": True, "show_utterances": True, "result_type": "single",
                           "end_window_size": int(self.cfg.get("end_window_ms", 700))}}
        if self.corpus:
            req["request"]["corpus"] = self.corpus
        return json.dumps(req, ensure_ascii=False).encode()

    async def _run(self) -> None:
        headers = {"X-Api-App-Key": config.secret(self.cfg["app_id_key"]) or "",
                   "X-Api-Access-Key": config.secret(self.cfg["token_key"]) or "",
                   "X-Api-Resource-Id": self.cfg["resource"], "X-Api-Connect-Id": str(uuid.uuid4())}
        try:
            async with websockets.connect(self.cfg["url"], additional_headers=headers, open_timeout=8, ssl=config.tls(self.cfg["url"]),
                                          proxy=None, max_size=None) as ws:
                await ws.send(_frame(_FULL_REQUEST, self._request()))
                ack = _parse(await ws.recv())
                if "error" in ack:
                    self.error = f"asr: {ack['error']}"
                    return
                reader = asyncio.create_task(self._read(ws))
                pending: bytes | None = None
                # Hold one chunk back so the final one can carry the last-packet flag.
                while True:
                    chunk = await self.queue.get()
                    if chunk is None:
                        await ws.send(_frame(_AUDIO, pending or b"\x00\x00" * 160, _LAST, _RAW))
                        break
                    if pending is not None:
                        await ws.send(_frame(_AUDIO, pending, 0, _RAW))
                    pending = chunk
                    if reader.done():
                        break
                await reader
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the loop
            self.error = f"asr: {type(exc).__name__}: {exc}"[:200]

    async def _read(self, ws) -> None:
        async for raw in ws:
            r = _parse(raw)
            if "error" in r:
                self.error = f"asr: {r['error']}"
                return
            result = r.get("result")
            if isinstance(result, list):  # result_type full
                result = result[0] if result else {}
            result = result or {}
            for u in result.get("utterances") or []:
                key = (u.get("start_time"), u.get("end_time"))
                if u.get("definite") and key not in self._done_keys:
                    self._done_keys.add(key)
                    self.partial = ""
                    self.ended_ms = int(u.get("end_time") or 0)
                    if (u.get("text") or "").strip():
                        self.on_final(u["text"].strip())
            live = [u for u in result.get("utterances") or [] if not u.get("definite")]
            text = (live[-1].get("text") if live else "") or ""
            if text and text != self.partial:
                self.partial = text
                self.on_partial(text)
            if r.get("_last"):
                return


class Utterance:
    """Push to talk: everything said while the key is held."""

    def __init__(self, cfg: dict, corpus: dict | None, on_partial: Callable[[str], None]):
        self.finals: list[str] = []
        self.text = ""  # so far
        self.on_partial = on_partial
        self.stream = Stream(cfg, corpus, self._partial, self.finals.append)

    @property
    def error(self) -> str | None:
        return self.stream.error

    def _partial(self, text: str) -> None:
        self.text = "".join(self.finals) + text
        self.on_partial(self.text)

    def start(self) -> None:
        self.stream.start()

    def feed(self, pcm: bytes) -> None:
        self.stream.feed(pcm)

    async def finish(self) -> str:
        # Trailing silence: the service drops the last word of a clip that
        # ends on its final syllable.
        self.stream.feed(b"\x00\x00" * 8000)
        self.stream.end()
        await self.stream.wait()
        return ("".join(self.finals) or self.stream.partial).strip()

    def cancel(self) -> None:
        self.stream.end()
        if self.stream.task:
            self.stream.task.cancel()


class Listener:
    """Always listening: the service finds where sentences start and end.
    on_speech fires on the first partial text of a sentence (to pause what is
    running), on_partial as it grows, on_final with the finished sentence."""

    MAX_SESSION_S = 600
    BYTES_PER_MS = 32  # 16 kHz, 16 bit
    KEPT = 20_000 * BYTES_PER_MS  # sound kept for the next session
    TRIES = 3  # refusals in a row before giving up

    def __init__(self, cfg: dict, corpus: Callable[[], dict], on_speech, on_partial, on_final, log=print, on_refused=lambda: None):
        self.cfg = cfg
        self.corpus = corpus
        self.on_speech, self.on_partial, self.on_final = on_speech, on_partial, on_final
        self.log, self.on_refused = log, on_refused
        self.refusals = 0
        self.stream: Stream | None = None
        self.started = 0.0
        self.talking = False
        self.closed = False
        self._watch: asyncio.Task | None = None
        self.sound = bytearray()  # the last of what the current session was fed
        self.fed = 0  # bytes it was fed in all

    def start(self) -> None:
        self._new()

    def _new(self, rest: bytes = b"") -> None:
        """A fresh session, which hears `rest` first."""
        old = self.stream
        # What the old session still finds is in `rest`: only the current one is listened to.
        s = Stream(self.cfg, self.corpus(), lambda t: s is self.stream and self._partial(t),
                   lambda t: s is self.stream and self._final(t))
        self.stream, self.sound, self.fed = s.start(), bytearray(), 0
        if rest:
            self._feed(rest)
        self.started = asyncio.get_running_loop().time()
        self._watch = asyncio.create_task(self._watch_stream(self.stream))
        if old:
            old.end()

    async def _watch_stream(self, s: Stream) -> None:
        await s.wait(timeout=10 ** 6)
        if not self.closed and s is self.stream:  # died on its own: reconnect
            self.refusals = self.refusals + 1 if refused(s.error) else 0
            if self.refusals >= self.TRIES:
                self.log(f"listener: session ended ({s.error}), giving up")
                self.closed = True
                self.on_refused()
                return
            self.log(f"listener: session ended ({s.error or 'closed'}), reconnecting")
            await asyncio.sleep(1)
            if not self.closed and s is self.stream:
                self._new()

    def _partial(self, text: str) -> None:
        self.refusals = 0
        if not self.talking:
            self.talking = True
            self.on_speech()
        self.on_partial(text)

    def _final(self, text: str) -> None:
        if not self.talking:  # short words can arrive final with no partial first
            self.on_speech()
        self.talking = False
        self.on_final(text)
        if not self.closed:
            self._new(self._since(self.stream.ended_ms))  # fresh hotwords/context for the next sentence

    def _since(self, ended_ms: int) -> bytes:
        """What was heard after a sentence ended. Its text comes a second or two
        later, and a "停" said meanwhile must not be lost with the old session."""
        start = (ended_ms + 200) * self.BYTES_PER_MS - (self.fed - len(self.sound))
        return bytes(self.sound[start:]) if ended_ms > 0 and 0 <= start < len(self.sound) else b""

    def _feed(self, pcm: bytes) -> None:
        self.sound += pcm
        self.fed += len(pcm)
        if len(self.sound) > 2 * self.KEPT:
            del self.sound[:-self.KEPT]
        self.stream.feed(pcm)

    def feed(self, pcm: bytes) -> None:
        if self.stream is None or self.closed:
            return
        if not self.talking and asyncio.get_running_loop().time() - self.started > self.MAX_SESSION_S:
            self._new()
        self._feed(pcm)

    def stop(self) -> None:
        self.closed = True
        if self.stream:
            self.stream.end()
