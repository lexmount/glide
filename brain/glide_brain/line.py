"""Tells the user what Glide is waiting for when an answer is late: a slow
connection, or a model that takes its time over a good one."""

from __future__ import annotations

import asyncio
import ssl
import time
from collections.abc import Awaitable, Callable
from urllib.parse import urlparse

SLOW = "Network connection is slow"
BUSY = "Model response is slow"
RECONNECTING = "Network is slow, reconnecting..."
SLOW_S = 2.0  # opening a connection takes well under a second on a good network


async def slow(url: str) -> bool:
    """Whether a new connection to the service takes long, or fails."""
    u = urlparse(url)
    tls = ssl.create_default_context() if u.scheme in ("https", "wss") else None
    if tls:  # nothing is sent: only the time counts, and a certificate is not a matter of speed
        tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
    try:
        _, w = await asyncio.wait_for(asyncio.open_connection(u.hostname, u.port or (443 if tls else 80), ssl=tls), SLOW_S)
    except (OSError, TimeoutError, asyncio.TimeoutError):
        return True
    w.close()
    return False


class Line:
    def __init__(self, hands, log):
        self.hands, self.log = hands, log
        self.notes: dict[object, str] = {}  # who is waiting: what to say about it
        self.shown = self.told = ""
        self.sender: asyncio.Task | None = None
        self.slow_at = float("-inf")  # when the connection was last found slow

    def say(self, who: object, text: str) -> None:
        if text:
            self.notes[who] = text
        else:
            self.notes.pop(who, None)
        now = next(iter(self.notes.values()), "")
        if now != self.shown:
            self.shown = now
            self.log(f"realtime: {'waiting: ' + now if now else 'no longer waiting'}")
            if not self.sender or self.sender.done():
                self.sender = asyncio.create_task(self._tell())

    async def _tell(self) -> None:
        while self.told != self.shown:  # one at a time, so that the last word stands
            self.told = self.shown
            await self.hands.note(self.told)

    def was_slow(self, since: float) -> bool:
        return self.slow_at >= since

    async def during(self, url: str, work: Awaitable, stuck: Callable[[], bool] = lambda: False,
                     late_s: float = 5, patient_s: float = 12):
        """Wait for `work`, and say so when it takes long. `stuck`: the request has
        not even gone out. After `late_s` a second connection is tried."""
        watch = asyncio.create_task(self._watch(url, stuck, late_s, patient_s))
        try:
            return await work
        finally:
            watch.cancel()

    async def _watch(self, url: str, stuck: Callable[[], bool], late_s: float, patient_s: float) -> None:
        who, t0, bad = object(), time.perf_counter(), False
        try:
            while True:
                await asyncio.sleep(0.5)
                late = time.perf_counter() - t0 > late_s
                if stuck() or late and not bad and await slow(url):
                    bad, self.slow_at = True, time.perf_counter()
                self.say(who, SLOW if bad else BUSY if time.perf_counter() - t0 > patient_s else "")
                if late:
                    await asyncio.sleep(2)
        finally:
            self.say(who, "")
