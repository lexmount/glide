"""Glide without a realtime model: speech recognition finds the sentences and
writes them down, a small model tells whether they were meant for Glide, and
the strong vision model does the work from the first step on.

Everything else (interruptions, picking a task up again, the checks) is
RealtimeFront's: only where the turns come from and who answers them differ.
Used when `realtime.model` is empty, for providers that have no model that
takes sound, pictures and tools in one session."""

from __future__ import annotations

import asyncio
import time

from .agent import STOP_ONLY, intent
from .realtime import UNREACHABLE, RealtimeFront, unreachable


class _NoSession:
    async def close(self) -> None:
        pass


class CaptionFront(RealtimeFront):
    QUIET_S = 8.0  # a sentence that never ends (the recognizer dropped it) holds a task up this long

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.talking = False
        self.so_far = ""  # the sentence as recognized while it was being said
        self.unjudged = False  # heard, and not yet known to be meant for Glide
        self.lost: asyncio.TimerHandle | None = None

    async def _run(self) -> None:
        self.ws, self.t_connected = _NoSession(), float("inf")  # nothing that could time out
        off = self.cfg.get("off", {})
        self.log(f"realtime: connected ({'typed tasks only' if 'voice' in off else 'speech recognition'}, then {self.precise.spec['model']})")
        if "tasks" not in off:
            asyncio.create_task(self._reach())
        await self._load_apps()
        while not self.closed:
            await self.outbox.get()  # there is no conversation to keep up to date

    async def _reach(self) -> None:
        """Speak to the model service once at the start: macOS asks for the local
        network then, not in the middle of the first task."""
        try:
            await self.precise.http.get(self.precise.spec["base_url"].rstrip("/") + "/models", timeout=8,
                                        headers={"Authorization": f"Bearer {self.precise.key}"})
        except Exception as exc:  # noqa: BLE001 - only a warning
            self.log(f"realtime: the model service cannot be reached: {type(exc).__name__}: {str(exc)[:120]}")
            if unreachable(exc):
                await self.hands.status("error", UNREACHABLE, [])

    def feed(self, pcm16k: bytes) -> None:
        pass  # speech recognition gets the sound

    # -- turns ------------------------------------------------------------

    def _begin(self) -> None:
        if not self.talking:
            self.talking = True
            self.early_opened, self.so_far = set(), ""
            self._speech_started()
        if self.lost:
            self.lost.cancel()
        self.lost = asyncio.get_running_loop().call_later(self.QUIET_S, self._never_ended)

    def _end(self) -> None:
        self.talking = False
        if self.lost:
            self.lost.cancel()
            self.lost = None

    def _never_ended(self) -> None:
        self.log("realtime: the sentence never ended, carrying on")
        self._end()
        self.exec_task = asyncio.create_task(self._not_for_us())

    async def _not_for_us(self) -> None:
        """Nothing to do: go on with what the sentence cut into, if anything."""
        if self.ahead:
            self.ahead.cancel()
            self.ahead = None
        if not await self._pick_up():
            self.task_open = False
            await self.hands.status("idle", "常听中" if self.listening else "")

    def partial(self, text: str) -> None:
        self._begin()
        self.so_far = text
        super().partial(text)

    def heard(self, text: str) -> None:
        self._begin()
        self._end()
        self.caption_at = time.perf_counter()

        def bare(s: str) -> str:
            return "".join(c for c in s if c.isalnum())
        if self.last_said and len(bare(text)) > 1 and bare(text) in bare(self.last_said):
            self.log(f"realtime: {text!r} is Glide's own voice, ignored")
            self.exec_task = asyncio.create_task(self._not_for_us())
            return
        if STOP_ONLY.match(text.strip()) or STOP_ONLY.match(self.so_far.strip()) and len(bare(text)) == len(bare(self.so_far)):
            # (The final pass likes to rewrite so short a sentence: "停下" comes back as "听下".)
            self.log(f"realtime: {text!r}, stopping")
            self.halt()
            asyncio.create_task(self.hands.status("stopped", "已停止", self.steps))
            return
        self._speech_stopped()
        self.unjudged = True
        self._speech_taken()

    async def _submit_text(self, text: str, t: float, show: str = "") -> None:
        self.unjudged = False  # typed: meant for Glide
        await super()._submit_text(text, t, show)

    def _judge(self, said: str) -> None:
        pass  # _decide asks before anything is done

    # -- answers ----------------------------------------------------------

    def _ask(self, retry: bool = True) -> None:
        self.t_active = self.t_ask = time.perf_counter()
        self.obs_consumed, self.asked_turn = True, self.turn
        self.ask_n += 1
        self.done_n = self.ask_n
        if self.exec_task and not self.exec_task.done() and self.exec_task is not asyncio.current_task():
            self.exec_task.cancel()  # one pair of hands
        self.exec_task = asyncio.create_task(self._decide())

    async def _decide(self) -> None:
        if self.unjudged:
            self.unjudged = False
            doing = (self.set_aside or {}).get("request")
            past = "\n".join(f"- 用户：{p['request']} → {p['result']}" for p in self.past[-3:])
            kind = await intent(self.checker, self.said or self.request, doing, past, self.log)
            self.log(f"realtime: {self.said or self.request!r} is a {kind} ({self.checker.last_ms:.0f} ms)")
            if kind == "stop":
                self.halt()
                await self.hands.status("stopped", "已停止", self.steps)
                return
            if kind == "chat":
                await self._not_for_us()
                return
        self.set_aside = None
        await self._take_over(self.request)


def front(cfg: dict, *a, **k) -> RealtimeFront:
    if not cfg["realtime"].get("model"):
        return CaptionFront(cfg, *a, **k)
    from .gemini_live import GeminiLiveFront, is_gemini_live

    if is_gemini_live(cfg["realtime"]):
        return GeminiLiveFront(cfg, *a, **k)
    return RealtimeFront(cfg, *a, **k)
