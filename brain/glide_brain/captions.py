"""Single-hop full-duplex voice & text frontend (ASR + SemanticGate + Fast Vision Driver).

Replaces the double-hop Realtime->Precise pipeline with one fast, zero-regex loop:
streaming ASR delivers live partials and final transcripts; `SemanticGate` classifies
turn intent (using both partial and final text to handle ASR homophones seamlessly)
and routes atomic OS commands in ~500 ms or delegates directly to the visual driver.
"""

from __future__ import annotations

import asyncio
import time

from .agent import intent
from .realtime import UNREACHABLE, RealtimeFront, unreachable
from .semantic_gate import TurnVerdict
from .text_utils import is_echo


class _NoSession:
    async def close(self) -> None:
        pass


class CaptionFront(RealtimeFront):
    QUIET_S = 6.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.talking = False
        self.so_far = ""
        self.unjudged = False
        self.lost: asyncio.TimerHandle | None = None

    async def _run(self) -> None:
        self.ws, self.t_connected = _NoSession(), float("inf")
        off = self.cfg.get("off", {})
        self.log(
            f"realtime: connected ({'typed tasks only' if 'voice' in off else 'ASR + SemanticGate'}, "
            f"driver {self.precise.spec['model']})"
        )
        if "tasks" not in off:
            asyncio.create_task(self._reach())
        await self._load_apps()
        while not self.closed:
            await self.outbox.get()

    async def _reach(self) -> None:
        try:
            await self.precise.http.get(
                self.precise.spec["base_url"].rstrip("/") + "/models",
                timeout=8,
                headers={"Authorization": f"Bearer {self.precise.key}"},
            )
        except Exception as exc:  # noqa: BLE001
            self.log(f"realtime: model service unreachable: {type(exc).__name__}: {str(exc)[:120]}")
            if unreachable(exc):
                await self.hands.status("error", UNREACHABLE, [])

    def feed(self, pcm16k: bytes) -> None:
        pass

    # -- turns ----------------------------------------------------------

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
        self.log("realtime: utterance timed out, resuming")
        self._end()
        self.exec_task = asyncio.create_task(self._not_for_us())

    async def _not_for_us(self) -> None:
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
        if self.last_said and is_echo(text, self.last_said):
            self.log(f"realtime: {text!r} is Glide's own voice, ignored")
            self.exec_task = asyncio.create_task(self._not_for_us())
            return
        self._speech_stopped()
        self.unjudged = True
        self._speech_taken()

    async def _submit_text(self, text: str, t: float, show: str = "") -> None:
        self.unjudged = False
        await super()._submit_text(text, t, show)

    def _judge(self, said: str) -> None:
        pass

    # -- answers --------------------------------------------------------

    def _ask(self, retry: bool = True) -> None:
        self.t_active = self.t_ask = time.perf_counter()
        self.obs_consumed, self.asked_turn = True, self.turn
        self.ask_n += 1
        self.done_n = self.ask_n
        if self.exec_task and not self.exec_task.done() and self.exec_task is not asyncio.current_task():
            self.exec_task.cancel()
        self.exec_task = asyncio.create_task(self._decide())

    async def _classify_utterance(
        self,
        said: str,
        *,
        active_task: str = "",
        recent_tasks: str = "",
        partial_hint: str = "",
        awaiting_answer: bool = False,
    ) -> TurnVerdict:
        kind = await intent(
            self.checker,
            said,
            active_task or None,
            recent_tasks,
            self.log,
            partial=partial_hint or self.so_far,
            awaiting_answer=awaiting_answer,
        )
        self.log(f"realtime: {said!r} -> {kind} ({self.checker.last_ms:.0f} ms)")
        if kind == "stop":
            return TurnVerdict(intent="STOP", addressed=True, complete=True, summary=said)
        if kind == "chat":
            return TurnVerdict(intent="SIDE_TALK", addressed=False, complete=True, summary=said)
        return TurnVerdict(intent="COMMAND", addressed=True, complete=True, summary=said)

    async def _decide(self) -> None:
        if self.unjudged:
            self.unjudged = False
            # Single-pass classification: reuse `_respond()`'s verdict (already preserving
            # partial_hint and awaiting_answer) instead of double-classifying.
            pre = getattr(self, "_preclassified", None)
            self._preclassified = None
            if pre is not None and pre[0] == self.turn:
                kind = pre[1].legacy_kind
            else:
                doing = (self.set_aside or {}).get("request")
                past = "\n".join(f"- 用户：{p['request']} → {p['result']}" for p in self.past[-3:])
                kind = await intent(
                    self.checker,
                    self.said or self.request,
                    doing,
                    past,
                    self.log,
                    partial=self.so_far,
                    awaiting_answer=self.asked,
                )
                self.log(f"realtime: {self.said or self.request!r} -> {kind} ({self.checker.last_ms:.0f} ms)")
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
