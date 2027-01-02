"""Single-hop full-duplex voice & text frontend (ASR + SemanticGate + Fast Vision Driver).

Replaces the double-hop Realtime->Precise pipeline with one fast, zero-regex loop:
- Idle voice utterances use ONE unified `SemanticGate.classify_and_route()` call in
  parallel with speculative 1280px screen capture (halving voice TTFA, enabling
  sub-second voice shortcuts, direct text-only Q&A, and immediate app prefetch).
- Mid-task ambient speech freezes desktop actuation (`_audio_gate`) WITHOUT killing
  in-flight read-only VLM inference: backchannels and side-talk resume instantaneously
  with 0 ms wasted replanning, STOP cancels in ~1 ms, and INSERT/QUESTION detours
  answer truthfully BEFORE the suspended original task resumes.
"""

from __future__ import annotations

import array
import asyncio
import collections
import math
import time

from .realtime import UNREACHABLE, RealtimeFront, unreachable
from .semantic_gate import FastRoute, TurnRoute, TurnVerdict
from .text_utils import bare_alnum, is_echo


class _NoSession:
    _is_noop = True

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
        self._speech_frozen = False
        self._soft_bg_speech = False
        self._soft_bg_escalate_db: float = -9.5
        self._unfrozen_partial_snap: str = ""
        self._bg_unfreeze_task: asyncio.Task | None = None
        self._frozen_task: asyncio.Task | None = None
        self._midtask_q: asyncio.Queue[tuple[str, str, float, float | None, float]] = asyncio.Queue()
        self._midtask_worker: asyncio.Task | None = None
        # Rolling acoustic proximity tracker (16kHz PCM16 RMS) using a robust median baseline
        # so distant office chatter is rejected while one loud bump never silences normal speech.
        self._pcm_ring: collections.deque[float] = collections.deque(maxlen=25)
        self._utt_rms: list[float] = []
        self._fg_samples: collections.deque[float] = collections.deque(maxlen=12)
        self._fg_rms: float = 0.0
        self._noise_rms: float = 0.004
        self._vad_voiced_streak: int = 0
        self._vad_frozen: bool = False
        self._vad_release_timer: asyncio.TimerHandle | None = None
        self._last_partial_stop_check: float = 0.0
        self._last_partial_stop_text: str = ""
        self._partial_stop_peeks: int = 0
        self._partial_stop_task: asyncio.Task | None = None
        self._last_utt_rel_db: float | None = None
        self._last_utt_rms: float = 0.0
        # Utterance stitcher & semantic EOU buffer so natural mid-sentence pauses
        # (e.g. verb clause + 0.8s pause + object clause) seamlessly merge instead of dropping.
        self._pending_clause: str = ""
        self._pending_clause_at: float = 0.0
        self._pending_clause_epoch: int = 0
        self._pending_clause_listening: bool = False
        self._pending_timer: asyncio.TimerHandle | None = None
        self._inflight_idle_text: str = ""
        self._inflight_idle_at: float = 0.0
        self._inflight_idle_epoch: int = 0
        self._stitched_text: str | None = None
        self._last_heard: str = ""
        self._flushing_clause: bool = False
        self._utt_start_at: float = 0.0
        self._speech_start_epoch: int = 0
        self._discard_next_prehalt: bool = False
        self._retired_partial_text: str = ""
        self._retired_at: float = 0.0
        self._halt_stream_rotated: bool = False
        self._pending_timeout_tokens: set[tuple[int, int]] = set()
        self._next_timeout_token: int = 0

    @property
    def _pending_timeout_checks(self) -> int:
        same_fn = getattr(self, "_is_same_task_yield", None)
        if same_fn is not None:
            return sum(1 for g, _ in self._pending_timeout_tokens if g == self._gen or same_fn(g))
        return sum(1 for g, _ in self._pending_timeout_tokens if g == self._gen)

    @_pending_timeout_checks.setter
    def _pending_timeout_checks(self, value: int) -> None:
        val = max(0, int(value))
        self._pending_timeout_tokens = {pair for pair in self._pending_timeout_tokens if pair[0] != self._gen}
        for i in range(val):
            self._pending_timeout_tokens.add((self._gen, -(i + 1)))

    def _midtask_busy(self) -> bool:
        cur = asyncio.current_task()
        worker_running = bool(
            self._midtask_worker
            and not self._midtask_worker.done()
            and self._midtask_worker is not cur
        )
        # Active speech keeps actuation blocked unless it was explicitly cleared as unchanged soft-bg chatter.
        unverified_talking = bool(
            self.talking
            and (
                not self._soft_bg_speech
                or (
                    bool(self._unfrozen_partial_snap)
                    and bare_alnum(self.so_far) != bare_alnum(self._unfrozen_partial_snap)
                )
            )
        )
        return (
            unverified_talking
            or self._vad_frozen
            or not self._midtask_q.empty()
            or self._pending_timeout_checks > 0
            or getattr(self, "_audio_feed_busy", 0) > 0
            or worker_running
        )

    def _cancel_vad_timer(self) -> None:
        if self._vad_release_timer is not None:
            self._vad_release_timer.cancel()
            self._vad_release_timer = None

    def _clear_vad_hold(self) -> None:
        self._cancel_vad_timer()
        self._vad_voiced_streak = 0
        self._vad_frozen = False

    def _release_vad_hold(self) -> None:
        self._vad_release_timer = None
        if not self._vad_frozen:
            return
        self._vad_frozen = False
        self._vad_voiced_streak = 0
        self._try_release_audio_gate()

    def _cancel_partial_stop(self) -> None:
        if self._partial_stop_task and not self._partial_stop_task.done():
            self._partial_stop_task.cancel()
        self._partial_stop_task = None
        self._last_partial_stop_text = ""
        self._partial_stop_peeks = 0

    def _can_release_audio_gate(self) -> bool:
        """True only when every active speech, classifier, queue, worker, feed check, late check, and timeout check is clear."""
        return (
            not self._audio_stopped
            and not self._speech_frozen
            and not self._vad_frozen
            and getattr(self, "_pending_speech_classify", 0) <= 0
            and not self._midtask_busy()
            and not getattr(self, "_late_check_pending", None)
        )

    def _try_release_audio_gate(self) -> None:
        """Unified gate release across caption workers, timeout checks, and audio feed polls."""
        if (
            not self._audio_stopped
            and getattr(self, "_pending_speech_classify", 0) <= 0
            and not self._midtask_busy()
            and not getattr(self, "_late_check_pending", None)
        ):
            self._speech_frozen = False
            self._audio_gate.set()

    def _release_speech_gate_if_idle(self) -> None:
        """Open the actuation gate only when every active speech, queue, worker, feed check, and timeout check is clear."""
        self._try_release_audio_gate()

    def on_listen_off(self) -> None:
        """Retire uncommitted idle voice fragments, in-flight idle classifications, and deferred timers."""
        self.listening = False
        self._listen_epoch = getattr(self, "_listen_epoch", 0) + 1
        self._clear_pending_clause()
        self._clear_vad_hold()
        self._cancel_partial_stop()
        was_soft_bg = self._soft_bg_speech
        self._soft_bg_speech = False
        if not self._speech_frozen and not was_soft_bg:
            self._end()
            self.so_far = ""
            if self.respond_task and not self.respond_task.done() and not (self.exec_task and not self.exec_task.done()):
                self.respond_task.cancel()
                self.respond_task = None
        elif self.talking:
            partial_txt = (self.so_far or "").strip()
            if bare_alnum(partial_txt):
                # Turning Live off mid-speech during an active task must still classify any
                # unfinished partial (including quiet/soft-bg speech) for STOP/UNCERTAIN before
                # the speech gate can reopen.
                gen0 = self._gen
                self._speech_frozen = True
                self._audio_gate.clear()
                self._next_timeout_token += 1
                tok = self._next_timeout_token
                self._pending_timeout_tokens.add((gen0, tok))
                self._end()
                rel_db, _ = self._measure_utterance_rel_db()
                asyncio.create_task(self._check_timed_out_partial(partial_txt, rel_db, gen0=gen0, tok=tok))
            else:
                self._end()
                self._release_speech_gate_if_idle()

    def _current_page_title(self) -> str:
        app = str((self.obs or {}).get("app") or "").strip()
        win = str((self.obs or {}).get("window") or "").strip()
        if app and win and win.lower() != app.lower():
            return f"{app} - {win}"
        return app or win

    def _clear_midtask_queue(self) -> None:
        while not self._midtask_q.empty():
            try:
                self._midtask_q.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _clear_pending_clause(self) -> None:
        if self._pending_timer:
            self._pending_timer.cancel()
            self._pending_timer = None
        self._pending_clause = ""
        self._pending_clause_at = 0.0
        self._pending_clause_epoch = self._listen_epoch
        self._pending_clause_listening = False
        self._inflight_idle_text = ""
        self._inflight_idle_at = 0.0
        self._inflight_idle_epoch = self._listen_epoch
        self._stitched_text = None
        self._flushing_clause = False
        self._last_heard = ""

    def _effective_caption(self) -> str:
        if self._stitched_text is not None:
            return self._stitched_text
        return self.caption() or self._last_heard

    def _clear_idle_inflight(self) -> None:
        self._inflight_idle_text = ""
        self._inflight_idle_at = 0.0
        self._inflight_idle_epoch = self._listen_epoch

    def _hold_incomplete_clause(
        self,
        said: str,
        verdict: TurnVerdict,
        *,
        listen_epoch: int | None = None,
    ) -> bool:
        """Hold a semantically incomplete opening fragment briefly so the user can finish speaking."""
        if listen_epoch is not None and listen_epoch != self._listen_epoch:
            return True
        if (
            self._flushing_clause
            or self.set_aside
            or verdict.complete
            or not verdict.addressed
            or verdict.intent in ("STOP", "BACKCHANNEL", "SIDE_TALK", "BACKGROUND")
        ):
            return False
        if len(bare_alnum(said)) > 120:
            return False
        hold_epoch = self._listen_epoch
        self._pending_clause = said
        self._pending_clause_at = time.perf_counter()
        self._pending_clause_epoch = hold_epoch
        self._pending_clause_listening = bool(self.listening)
        self._clear_idle_inflight()
        if self._pending_timer:
            self._pending_timer.cancel()
        self._pending_timer = asyncio.get_running_loop().call_later(2.0, self._flush_pending_clause, hold_epoch)
        self.task_open = False
        self.log(f"realtime: holding incomplete clause {said!r} (waiting up to 2.0s for continuation)")
        asyncio.create_task(self.hands.status("listening", f"{said}…"))
        return True

    def _flush_pending_clause(self, epoch: int | None = None) -> None:
        self._pending_timer = None
        held_epoch = self._pending_clause_epoch
        held_listening = self._pending_clause_listening
        clause = self._pending_clause.strip()
        self._pending_clause = ""
        self._pending_clause_at = 0.0
        self._pending_clause_listening = False
        if (
            not clause
            or self.talking
            or self.closed
            or (epoch is not None and epoch != self._listen_epoch)
            or held_epoch != self._listen_epoch
            or (held_listening and not self.listening)
        ):
            return
        self.log(f"realtime: flushing held clause {clause!r}")
        self._stitched_text = clause
        self._flushing_clause = True
        self.caption_at = time.perf_counter()
        self.t_stop = self.caption_at
        self.unjudged = True
        self._speech_taken()

    def halt(self, *, rotate_listener: bool = True, keep_open_utterance: bool = False) -> None:
        rotated = self._rotate_listener() if (rotate_listener and not keep_open_utterance) else False
        was_open = self.talking
        prev_so_far = self.so_far if was_open else ""
        if not keep_open_utterance:
            self._end()
        self._last_heard = ""
        self._halt_stream_rotated = rotated
        self._discard_next_prehalt = (not keep_open_utterance) and was_open and not rotated
        self._retired_partial_text = prev_so_far if self._discard_next_prehalt else ""
        self._retired_at = time.perf_counter() if self._discard_next_prehalt else 0.0
        self._pending_timeout_tokens.clear()
        self._clear_pending_clause()
        self._clear_midtask_queue()
        cur = asyncio.current_task()
        if self._midtask_worker and not self._midtask_worker.done() and self._midtask_worker is not cur:
            self._midtask_worker.cancel()
        self._midtask_worker = None
        self._frozen_task = None
        self._speech_frozen = False
        self._soft_bg_speech = False
        self._clear_vad_hold()
        self._cancel_partial_stop()
        if self._bg_unfreeze_task and not self._bg_unfreeze_task.done():
            self._bg_unfreeze_task.cancel()
        self._bg_unfreeze_task = None
        self._audio_gate.set()
        super().halt(rotate_listener=False)
        if keep_open_utterance and was_open:
            # Keep the live utterance attached to the new halt epoch so mid-sentence
            # stop-then-switch continuations ("never mind, open X instead") arrive intact!
            self._speech_start_epoch = self._halt_epoch
            self.talking = True
            self.so_far = prev_so_far

    def _retire_open_speech_for_new_task(self) -> None:
        """Retire any lingering quiet/open partial from a superseded task so it cannot freeze or pollute the new task."""
        rotated = self._rotate_listener()
        was_open = self.talking
        prev_so_far = self.so_far if was_open else ""
        self._end()
        self._soft_bg_speech = False
        self._speech_frozen = False
        self._clear_vad_hold()
        self._cancel_partial_stop()
        self._unfrozen_partial_snap = ""
        self._audio_gate.set()
        self._halt_stream_rotated = rotated
        if was_open and not rotated:
            self._halt_epoch += 1
            self._discard_next_prehalt = True
            self._retired_partial_text = prev_so_far
            self._retired_at = time.perf_counter()
        elif rotated:
            self._discard_next_prehalt = False
            self._retired_partial_text = ""
            self._retired_at = 0.0

    def submit(self, text: str) -> None:
        self._clear_pending_clause()
        self._retire_open_speech_for_new_task()
        super().submit(text)

    def key_down(self) -> None:
        self._clear_pending_clause()
        super().key_down()

    async def key_up(self, text: str) -> None:
        self._clear_pending_clause()
        await super().key_up(text)

    async def reset(self, *, rotate_listener: bool = True) -> None:
        rotated = self._rotate_listener() if rotate_listener else False
        was_open = self.talking
        prev_so_far = self.so_far if was_open else ""
        self._end()
        self._last_heard = ""
        self._halt_stream_rotated = rotated
        self._discard_next_prehalt = was_open and not rotated
        self._retired_partial_text = prev_so_far if self._discard_next_prehalt else ""
        self._retired_at = time.perf_counter() if self._discard_next_prehalt else 0.0
        self._pending_timeout_tokens.clear()
        self._clear_pending_clause()
        self._clear_midtask_queue()
        cur = asyncio.current_task()
        if self._midtask_worker and not self._midtask_worker.done() and self._midtask_worker is not cur:
            self._midtask_worker.cancel()
        self._midtask_worker = None
        self._frozen_task = None
        self._speech_frozen = False
        self._soft_bg_speech = False
        self._clear_vad_hold()
        self._cancel_partial_stop()
        self._fg_samples.clear()
        self._fg_rms = 0.0
        self._pcm_ring.clear()
        self._utt_rms.clear()
        self._noise_rms = 0.004
        if self._bg_unfreeze_task and not self._bg_unfreeze_task.done():
            self._bg_unfreeze_task.cancel()
        self._bg_unfreeze_task = None
        self._audio_gate.set()
        await super().reset(rotate_listener=False)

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
        if len(pcm16k) < 4:
            return
        n_samples = len(pcm16k) // 2
        samples = array.array("h")
        samples.frombytes(pcm16k[: n_samples * 2])
        if not samples:
            return
        # Fast subsampled RMS (every 4th sample is plenty for 16 kHz loudness tracking).
        sq = 0.0
        cnt = 0
        for s in samples[::4]:
            sq += s * s
            cnt += 1
        rms = math.sqrt(sq / max(1, cnt)) / 32768.0
        if not self.speaking or self.talking:
            self._pcm_ring.append(rms)
        if not self.talking and not self.speaking and not self._is_task_busy() and rms < 0.025:
            self._noise_rms = max(0.002, min(0.015, self._noise_rms * 0.92 + rms * 0.08))
        if self.talking and rms > 0.004:
            self._utt_rms.append(rms)
            if self._soft_bg_speech and self._fg_rms > 0.0:
                live_db = self._live_recent_rel_db()
                if live_db is not None and live_db > self._soft_bg_escalate_db and self._is_task_busy():
                    self._soft_bg_speech = False
                    self._soft_bg_escalate_db = -9.5
                    self._speech_frozen = True
                    self._partial_speech_gen = self._gen
                    self._audio_gate.clear()
                    self.t_speech_start = time.perf_counter()
                    self.log(f"realtime: foreground speech escalated (rel_db={live_db:.1f}; actuation gated)")
                    self._schedule_bg_unfreeze(self._gen)
        elif not self.talking and not self.speaking and not self._speech_frozen and self._is_task_busy():
            # 200 ms local VAD onset gate: freeze desktop actuation on foreground vocal onset
            # BEFORE cloud ASR returns its first partial (~600-1200 ms) so STOP never leaks actions.
            live_db = self._live_recent_rel_db()
            vad_thresh = max(0.014, self._noise_rms * 3.0)
            is_fg_voice = rms >= vad_thresh and (live_db is None or live_db > -10.5)
            if is_fg_voice:
                self._vad_voiced_streak += 1
                if self._vad_voiced_streak >= 2:
                    if not self._vad_frozen:
                        self._vad_frozen = True
                        self._audio_gate.clear()
                        self.log(f"realtime: local VAD speech onset (rms={rms:.3f}; actuation gated)")
                    self._cancel_vad_timer()
                    try:
                        self._vad_release_timer = asyncio.get_running_loop().call_later(1.2, self._release_vad_hold)
                    except RuntimeError:
                        pass
            else:
                self._vad_voiced_streak = 0

    def _is_task_busy(self) -> bool:
        route_busy = bool(getattr(self, "_route_task", None) and not self._route_task.done())
        routing_active = getattr(self, "_routing_gen", None) is not None and self._routing_gen == self._gen
        return bool(
            (self.exec_task and not self.exec_task.done() and self.task_open and self.request)
            or route_busy
            or routing_active
            or (self.task_open and bool(self.request))
            or self._speech_frozen
            or self._pending_timeout_checks > 0
        )

    def _live_recent_rel_db(self) -> float | None:
        if self._fg_rms <= 0.0:
            return None
        recent = [v for v in (self._utt_rms[-10:] or list(self._pcm_ring)[-10:]) if v > 0.004]
        if not recent:
            return None
        recent.sort()
        rms = recent[int(0.75 * (len(recent) - 1))]
        return 20.0 * math.log10(max(rms, 1e-6) / max(self._fg_rms, 1e-6))

    def _cancel_bg_unfreeze(self) -> None:
        if self._bg_unfreeze_task and not self._bg_unfreeze_task.done():
            self._bg_unfreeze_task.cancel()
        self._bg_unfreeze_task = None

    def _schedule_bg_unfreeze(self, gen0: int) -> None:
        self._cancel_bg_unfreeze()
        if self._fg_rms <= 0.0:
            return
        self._bg_unfreeze_task = asyncio.create_task(self._maybe_unfreeze_long_chatter(gen0))

    async def _maybe_unfreeze_long_chatter(self, gen0: int) -> None:
        """Unfreeze actuation early when long (>2.2s) off-axis room chatter is clearly not addressed to Glide."""
        try:
            await asyncio.sleep(2.2)
            if (
                self.closed
                or not self.talking
                or not self._speech_frozen
                or self._gen != gen0
                or self._audio_stopped
            ):
                return
            live_db = self._live_recent_rel_db()
            partial_txt = (self.so_far or "").strip()
            if live_db is None or live_db > -5.5 or not bare_alnum(partial_txt):
                return
            partial_snap = partial_txt
            verdict = await self._classify_utterance(
                partial_txt,
                active_task=self.request,
                partial_hint=partial_txt,
                awaiting_answer=self.asked,
                acoustic_rel_db=live_db,
            )
            if self.closed or self._gen != gen0 or self._audio_stopped or not self.talking:
                return
            if (verdict.intent == "STOP" and verdict.addressed) or verdict.uncertain or verdict.intent == "UNCERTAIN":
                self.log(f"realtime: long partial {partial_txt!r} -> {verdict.intent}; halting safely")
                self._clear_midtask_queue()
                self._speech_frozen = False
                self._soft_bg_speech = False
                self.halt()
                await self.hands.status("stopped", "Stopped", self.steps)
                return
            if not verdict.addressed and verdict.intent in ("BACKGROUND", "SIDE_TALK"):
                # Re-check BOTH loudness AND unchanged partial text right before releasing:
                # if the transcript changed (e.g. a quiet "stop" arrived at unchanged volume),
                # never release actuation based on a stale BACKGROUND verdict!
                now_db = self._live_recent_rel_db()
                cur_partial = (self.so_far or "").strip()
                if now_db is not None and now_db <= -5.5 and cur_partial == partial_snap:
                    self._speech_frozen = False
                    self._soft_bg_speech = True
                    self._unfrozen_partial_snap = partial_snap
                    # Prevent immediate re-escalation oscillation at the same bystander volume;
                    # only escalate if a genuinely louder foreground voice jumps in (+3.5 dB or >= -4.0 dB).
                    self._soft_bg_escalate_db = min(-3.5, max(-9.5, now_db + 3.5))
                    self._try_release_audio_gate()
                    self.log(
                        f"realtime: long off-axis chatter -> {verdict.intent} "
                        f"(rel_db={now_db:.1f}); releasing actuation gate early"
                    )
        except asyncio.CancelledError:
            return
        except Exception:
            return

    def _measure_utterance_rel_db(self) -> tuple[float | None, float]:
        """Compute utterance speech RMS and relative dB vs calibrated foreground user."""
        vals = [v for v in (self._utt_rms or list(self._pcm_ring)) if v > 0.004]
        if not vals:
            return None, 0.0
        vals.sort()
        # 75th percentile captures active speech peak without transient click spikes.
        utt_rms = vals[int(0.75 * (len(vals) - 1))]
        if self._fg_rms <= 0.0:
            return None, utt_rms
        rel_db = 20.0 * math.log10(max(utt_rms, 1e-6) / max(self._fg_rms, 1e-6))
        return rel_db, utt_rms

    def _update_fg_baseline(self, utt_rms: float) -> None:
        if utt_rms <= 0.012:
            return
        self._fg_samples.append(utt_rms)
        ordered = sorted(self._fg_samples)
        # Median resists single transient bumps/coughs from inflating the threshold and muting speech.
        self._fg_rms = ordered[len(ordered) // 2]

    # -- turns ----------------------------------------------------------

    def _begin(self) -> None:
        self._clear_vad_hold()
        if not self.talking:
            self.talking = True
            self._utt_start_at = time.perf_counter()
            self._speech_start_epoch = self._halt_epoch
            self._partial_stop_peeks = 0
            self.early_opened, self.so_far = set(), ""
            self._utt_rms = [v for v in list(self._pcm_ring)[-8:] if v > 0.004]
            if self._pending_timer:
                self._pending_timer.cancel()
                self._pending_timer = None
            busy = self._is_task_busy()
            if busy:
                live_db = self._live_recent_rel_db()
                if live_db is not None and live_db <= -11.0 and not self._speech_frozen and self._audio_gate.is_set():
                    # Clearly far-field background voice (>3.5x quieter than calibrated foreground):
                    # keep desktop actuation fluid while still classifying on final or escalating if louder.
                    self._soft_bg_speech = True
                    self._soft_bg_escalate_db = -9.5
                    self._partial_speech_gen = self._gen
                    self.t_speech_start = self._utt_start_at
                    self.log(f"realtime: distant speech started (rel_db={live_db:.1f}; keeping actuation active)")
                else:
                    # Full-duplex freeze-actuation-preserve-inference: immediately lock desktop
                    # actuation so ZERO clicks/keys fire during speech, while letting read-only
                    # VLM planning finish so backchannels/side-talk incur 0 ms wasted replanning!
                    self._soft_bg_speech = False
                    self._speech_frozen = True
                    self._partial_speech_gen = self._gen
                    self._audio_gate.clear()
                    self.t_speech_start = self._utt_start_at
                    self.log("realtime: speech started (actuation gated, preserving inference)")
                    self._schedule_bg_unfreeze(self._gen)
            else:
                self._speech_frozen = False
                self._soft_bg_speech = False
                self._partial_speech_gen = -1
                self._speech_started()
        if self.lost:
            self.lost.cancel()
        self.lost = asyncio.get_running_loop().call_later(self.QUIET_S, self._never_ended)

    def _end(self) -> None:
        self.talking = False
        self._unfrozen_partial_snap = ""
        self._partial_speech_gen = -1
        self._cancel_bg_unfreeze()
        if self.lost:
            self.lost.cancel()
            self.lost = None

    def _never_ended(self) -> None:
        partial_txt = (self.so_far or "").strip()
        was_soft_bg = self._soft_bg_speech
        self._soft_bg_speech = False
        self.log("realtime: utterance timed out, handling partial safely")
        p_gen = int(getattr(self, "_partial_speech_gen", -1))
        same_partial_yield = p_gen >= 0 and (
            self._is_same_task_yield(p_gen) if hasattr(self, "_is_same_task_yield") else (self._gen == p_gen)
        )
        # If this partial belonged to a superseded task (different lineage), discard it cleanly
        # without freezing the replacement task!
        if p_gen >= 0 and not same_partial_yield:
            self._end()
            self._release_speech_gate_if_idle()
            return
        if (self._speech_frozen or was_soft_bg or same_partial_yield) and bare_alnum(partial_txt):
            # Synchronously freeze actuation AND register a generation-scoped pending token BEFORE
            # clearing `self.talking` so quiet STOP timeouts cannot keep acting during classification.
            gen0 = p_gen if p_gen >= 0 else self._gen
            self._speech_frozen = True
            self._audio_gate.clear()
            self._next_timeout_token += 1
            tok = self._next_timeout_token
            self._pending_timeout_tokens.add((gen0, tok))
            self._end()
            rel_db, _ = self._measure_utterance_rel_db()
            asyncio.create_task(self._check_timed_out_partial(partial_txt, rel_db, gen0=gen0, tok=tok))
            return
        self._end()
        if self._speech_frozen or was_soft_bg or self._is_task_busy():
            self._release_speech_gate_if_idle()
            return
        self.exec_task = asyncio.create_task(self._not_for_us())

    async def _check_timed_out_partial(
        self,
        partial_txt: str,
        rel_db: float | None,
        *,
        gen0: int,
        tok: int = 0,
    ) -> None:
        """On a dangling partial that never finalized, halt ONLY if it was a STOP/UNCERTAIN; otherwise resume safely."""
        cls_tok = self._begin_speech_classify(gen0)
        try:
            verdict = await self._classify_utterance(
                partial_txt,
                active_task=self.request,
                partial_hint=partial_txt,
                awaiting_answer=self.asked,
                acoustic_rel_db=rel_db,
            )
            if self._audio_stopped:
                return
            same_task = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
            if not same_task:
                return
            if (verdict.intent == "STOP" and verdict.addressed) or verdict.uncertain or verdict.intent == "UNCERTAIN":
                self.log(f"realtime: timed-out partial {partial_txt!r} -> {verdict.intent}; halting safely")
                self._clear_midtask_queue()
                self._speech_frozen = False
                self.halt()
                await self.hands.status("stopped", "Stopped", self.steps)
                return
        finally:
            self._pending_timeout_tokens.discard((gen0, tok))
            self._end_speech_classify(cls_tok)
            same_release = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
            if same_release:
                self._release_speech_gate_if_idle()

    async def _not_for_us(self) -> None:
        if self.ahead:
            self.ahead.cancel()
            self.ahead = None
        if not await self._pick_up():
            self.task_open = False
            await self.hands.status("idle", "Listening" if self.listening else "")

    async def _check_retired_disjoint_stop(self, text: str, *, gen0: int, tok: int = 0) -> None:
        """Safety-only STOP check when a disjoint partial/final arrives before a retired unrotated stream finalizes.

        Gates actuation while classifying and NEVER attributes the utterance as a command/revision — ONLY halts on STOP!
        """
        cls_tok = self._begin_speech_classify(gen0)
        self._audio_gate.clear()
        try:
            verdict = await self._classify_utterance(
                text,
                active_task=self.request,
                partial_hint=text,
                awaiting_answer=self.asked,
            )
            if self.closed or self._audio_stopped:
                return
            same_task = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
            if not same_task:
                return
            if verdict.intent == "STOP" and verdict.addressed:
                self.log(f"realtime: disjoint partial during retired stream {text!r} -> STOP; halting safely")
                self._clear_midtask_queue()
                self._speech_frozen = False
                self._discard_next_prehalt = False
                self._retired_partial_text = ""
                self.halt()
                await self.hands.status("stopped", "Stopped", self.steps)
        finally:
            if tok:
                self._pending_timeout_tokens.discard((gen0, tok))
            self._end_speech_classify(cls_tok)
            same_release = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
            if same_release:
                self._release_speech_gate_if_idle()

    def _spawn_retired_stop_check(self, text: str) -> None:
        """Synchronously lock actuation and register a lineage-scoped STOP check before scheduling."""
        gen0 = self._gen
        self._next_timeout_token += 1
        tok = self._next_timeout_token
        self._pending_timeout_tokens.add((gen0, tok))
        self._audio_gate.clear()
        try:
            asyncio.get_running_loop().create_task(
                self._check_retired_disjoint_stop(text.strip(), gen0=gen0, tok=tok)
            )
        except RuntimeError:
            self._pending_timeout_tokens.discard((gen0, tok))
            self._release_speech_gate_if_idle()

    def _is_self_echo_partial(self, text: str) -> bool:
        """True when a partial arriving during active TTS playback is clearly Glide's own speaker bleed."""
        if not self.last_said or self.asked:
            return False
        if self._is_recent_self_echo(text):
            return True
        if self.speaking or (time.perf_counter() - getattr(self, "last_said_at", 0.0)) <= 1.5:
            a, b = bare_alnum(text), bare_alnum(self.last_said)
            if len(a) >= 2 and b and a in b:
                return True
        return False

    async def _peek_partial_stop(self, partial_txt: str, gen0: int) -> None:
        """Fast non-blocking STOP-only check on live mid-task partials so STOP halts before EOU."""
        try:
            verdict = await self._classify_utterance(
                partial_txt,
                active_task=self.request,
                partial_hint=partial_txt,
                awaiting_answer=self.asked,
                acoustic_rel_db=self._live_recent_rel_db(),
            )
            if self.closed or self._audio_stopped or not self.talking:
                return
            same_task = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
            if not same_task:
                return
            if verdict.intent == "STOP" and verdict.addressed and not verdict.uncertain:
                self.log(f"realtime: early partial STOP {partial_txt!r}; halting immediately")
                self._clear_midtask_queue()
                self._speech_frozen = False
                self._soft_bg_speech = False
                self.halt(rotate_listener=False, keep_open_utterance=True)
                await self.hands.status("stopped", "Stopped", self.steps)
        except asyncio.CancelledError:
            return
        except Exception:
            return

    def partial(self, text: str) -> None:
        if self._discard_next_prehalt:
            # While an unrotated superseded utterance has not finalized via `heard()`, NEVER clear
            # `_discard_next_prehalt` and NEVER attribute any partial/final as a command to the
            # replacement task. For ANY changed non-empty partial while the replacement task is busy
            # (even sharing a short prefix like "st" -> "staff" -> "stop"), run a STOP-only safety check!
            old_n = bare_alnum(self._retired_partial_text)
            new_n = bare_alnum(text)
            if new_n and new_n != old_n and self._is_task_busy():
                self._spawn_retired_stop_check(text)
            return
        if not self.talking and self._is_self_echo_partial(text):
            return
        self._begin()
        self.so_far = text
        # If early-unfreeze marked an earlier partial as soft-bg chatter and the transcript now
        # changes (e.g. a quiet "stop" arrives at the same volume), re-freeze actuation immediately!
        if (
            self._soft_bg_speech
            and self._unfrozen_partial_snap
            and self._is_task_busy()
            and bare_alnum(text)
            and bare_alnum(text) != bare_alnum(self._unfrozen_partial_snap)
        ):
            self._soft_bg_speech = False
            self._unfrozen_partial_snap = ""
            self._speech_frozen = True
            self._audio_gate.clear()
            self._schedule_bg_unfreeze(self._gen)
        # Bounded early STOP peek ONLY on short standalone foreground mid-task partials
        # (<= 12 alnum chars, at most 2 peeks per utterance, >= 0.85s apart). Local 200ms VAD
        # already locks `_audio_gate` so ZERO clicks/keys can leak while longer commands are spoken!
        norm_p = bare_alnum(text)
        now_p = time.perf_counter()
        if (
            self._speech_frozen
            and not self._audio_stopped
            and self._is_task_busy()
            and 1 <= len(norm_p) <= 12
            and self._partial_stop_peeks < 2
            and norm_p != self._last_partial_stop_text
            and (now_p - self._last_partial_stop_check) >= 0.85
            and (self._partial_stop_task is None or self._partial_stop_task.done())
        ):
            self._last_partial_stop_check = now_p
            self._last_partial_stop_text = norm_p
            self._partial_stop_peeks += 1
            try:
                self._partial_stop_task = asyncio.get_running_loop().create_task(
                    self._peek_partial_stop(text.strip(), self._gen)
                )
            except RuntimeError:
                pass
        super().partial(text)

    def _is_recent_self_echo(self, text: str) -> bool:
        if not self.last_said or self.asked:
            return False
        if not self.speaking and (time.perf_counter() - getattr(self, "last_said_at", 0.0)) > 4.0:
            return False
        return is_echo(text, self.last_said)

    def heard(self, text: str) -> None:
        discard_prehalt = self._discard_next_prehalt
        prev_retired_partial = self._retired_partial_text
        self._discard_next_prehalt = False
        self._retired_partial_text = ""
        self._retired_at = 0.0
        was_talking = self.talking
        now = time.perf_counter()
        # Check pre-halt discard BEFORE calling `_begin()` so a stale pre-halt final can NEVER
        # call `_begin()` and permanently freeze a newly submitted task's actuation gate!
        if (
            discard_prehalt
            or (was_talking and self._speech_start_epoch != self._halt_epoch)
            or (not was_talking and not self._halt_stream_rotated and self.t_halt > 0 and (now - self.t_halt) < 0.8)
        ):
            self.log(f"realtime: discarded pre-halt late transcript {text!r}")
            if was_talking:
                self._end()
            self._soft_bg_speech = False
            self._release_speech_gate_if_idle()
            # If a replacement task is actively running, STILL run a STOP-only safety check on any
            # disjoint/new final utterance (NEVER attributing it as a command/revision, ONLY halting on STOP!).
            new_n = bare_alnum(text)
            old_n = bare_alnum(prev_retired_partial)
            if discard_prehalt and self._is_task_busy() and not self._audio_stopped and new_n and new_n != old_n:
                self._spawn_retired_stop_check(text)
            return
        self._begin()
        self._end()
        now = time.perf_counter()
        rel_db, utt_rms = self._measure_utterance_rel_db()
        self._last_utt_rel_db = rel_db
        self._last_utt_rms = utt_rms
        self.caption_at = now
        self._speech_stopped()
        was_soft_bg = self._soft_bg_speech
        self._soft_bg_speech = False
        if self._is_recent_self_echo(text):
            self.log(f"realtime: {text!r} is Glide's own voice, ignored")
            if self._speech_frozen or was_soft_bg or self._is_task_busy():
                self._release_speech_gate_if_idle()
                return
            self.exec_task = asyncio.create_task(self._not_for_us())
            return

        if self._speech_frozen or (was_soft_bg and self._is_task_busy()):
            # Synchronously lock actuation BEFORE classifying a finalized quiet/foreground utterance
            # so a quiet STOP final cannot let pending desktop clicks/keys fire during classification.
            self._speech_frozen = True
            self._audio_gate.clear()
            # NEVER cancel an in-flight mid-task classification when trailing background noise
            # arrives: serialize in FIFO order stamped with enqueue-time `self._gen`, per-utterance
            # RMS, and listener epoch so queued Task A speech can NEVER be attributed to newer Task C!
            self._midtask_q.put_nowait(
                (text.strip(), self.so_far, self.t_stop, rel_db, utt_rms, self._listen_epoch, bool(self.listening), self._gen)
            )
            if not self._midtask_worker or self._midtask_worker.done():
                self._midtask_worker = asyncio.create_task(self._drain_midtask_queue())
            self._frozen_task = self._midtask_worker
            return

        clean = text.strip()
        self._last_heard = clean
        if self._pending_timer:
            self._pending_timer.cancel()
            self._pending_timer = None
        prefix = ""
        started_in_window = (self._utt_start_at - self._pending_clause_at) <= 4.5 or (now - self._pending_clause_at) <= 4.5
        if self._pending_clause and self._pending_clause_epoch == self._listen_epoch and started_in_window:
            prefix = self._pending_clause
            self._pending_clause = ""
            self._pending_clause_at = 0.0
            self._pending_clause_listening = False
        elif (
            self._inflight_idle_text
            and self._inflight_idle_epoch == self._listen_epoch
            and ((self._utt_start_at - self._inflight_idle_at) <= 4.0 or (now - self._inflight_idle_at) <= 4.0)
            and not self.steps
            and not self.t_first_action
        ):
            prefix = self._inflight_idle_text
            self._inflight_idle_text = ""
            self._inflight_idle_at = 0.0
        elif self._pending_clause and self._pending_clause_epoch != self._listen_epoch:
            self._pending_clause = ""
            self._pending_clause_at = 0.0
            self._pending_clause_listening = False
        if prefix and clean and bare_alnum(clean) != bare_alnum(prefix):
            # Guard against faint stray trailing background words (rel_db <= -10 dB) corrupting
            # an already-captured foreground command — keep & flush the held foreground prefix!
            if self._last_utt_rel_db is not None and self._last_utt_rel_db <= -10.0 and len(bare_alnum(clean)) <= 8:
                self.log(f"realtime: ignoring faint trailing fragment {clean!r} (rel_db={self._last_utt_rel_db:.1f}) while keeping {prefix!r}")
                self._pending_clause = prefix
                self._pending_clause_at = now
                self._pending_clause_epoch = self._listen_epoch
                self._pending_clause_listening = bool(self.listening)
                self._last_heard = prefix
                if self._pending_timer:
                    self._pending_timer.cancel()
                self._pending_timer = asyncio.get_running_loop().call_later(
                    0.4, self._flush_pending_clause, self._listen_epoch
                )
                return
            combined = f"{prefix} {clean}"
            self.log(f"realtime: stitched continuation {prefix!r} + {clean!r} -> {combined!r}")
            self._stitched_text = combined
        else:
            self._stitched_text = None
        self._flushing_clause = False
        eff = self._stitched_text or clean
        if bare_alnum(eff):
            self._inflight_idle_text = eff
            self._inflight_idle_at = now
            self._inflight_idle_epoch = self._listen_epoch
        self.unjudged = True
        self._speech_taken()

    async def _drain_midtask_queue(self) -> None:
        """Process queued mid-task utterances strictly in order; STOP preempts queued redirects."""
        try:
            while not self._midtask_q.empty():
                q_item = self._midtask_q.get_nowait()
                if len(q_item) >= 8:
                    said, partial_hint, t_stop, rel_db, utt_rms, q_epoch, q_was_listening, gen0 = q_item[:8]
                elif len(q_item) >= 7:
                    said, partial_hint, t_stop, rel_db, utt_rms, q_epoch, q_was_listening = q_item[:7]
                    gen0 = self._gen
                elif len(q_item) >= 6:
                    said, partial_hint, t_stop, rel_db, utt_rms, q_epoch = q_item[:6]
                    q_was_listening = bool(self.listening)
                    gen0 = self._gen
                else:
                    said, partial_hint, t_stop, rel_db, utt_rms = q_item[:5]
                    q_epoch = self._listen_epoch
                    q_was_listening = bool(self.listening)
                    gen0 = self._gen
                same_task = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
                if not same_task or self._audio_stopped:
                    continue
                await self._handle_midtask_speech(
                    said,
                    partial_hint,
                    t_stop,
                    rel_db,
                    utt_rms,
                    gen0=gen0,
                    listen_epoch=q_epoch,
                    listen_was_on=q_was_listening,
                )
        finally:
            # Never unfreeze while the user is actively speaking or a timed-out partial check is in flight!
            self._release_speech_gate_if_idle()

    async def _answer_detour_preemptible(self, said: str, past: str, gen0: int) -> tuple[str | None, bool]:
        """Answer a detour/question while polling `_midtask_q` so STOP/UNCERTAIN preempts immediately."""
        detour_t = asyncio.create_task(self._answer_detour_now(said))
        deferred_items: list[tuple] = []
        stop_hit = False
        try:
            while not detour_t.done():
                same_detour = self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == gen0)
                if not same_detour or self._audio_stopped:
                    detour_t.cancel()
                    await asyncio.gather(detour_t, return_exceptions=True)
                    return None, True
                if not self._midtask_q.empty():
                    q_item = self._midtask_q.get_nowait()
                    q_said, q_part, _, q_db, _ = q_item[:5]
                    q_epoch = q_item[5] if len(q_item) >= 6 else None
                    q_was_on = bool(q_item[6]) if len(q_item) >= 7 else False
                    q_gen0 = q_item[7] if len(q_item) >= 8 else gen0
                    q_same = self._is_same_task_yield(q_gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == q_gen0)
                    if not q_same:
                        continue
                    if bare_alnum(q_said):
                        cls_tok_d = self._begin_speech_classify(q_gen0)
                        try:
                            qv = await self._classify_utterance(
                                q_said,
                                active_task=self.request,
                                recent_tasks=past,
                                partial_hint=q_part,
                                awaiting_answer=self.asked,
                                acoustic_rel_db=q_db,
                            )
                        finally:
                            self._end_speech_classify(cls_tok_d)
                        q_still_same = self._is_same_task_yield(q_gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == q_gen0)
                        if not q_still_same or self._audio_stopped:
                            detour_t.cancel()
                            await asyncio.gather(detour_t, return_exceptions=True)
                            return None, True
                        if (qv.intent == "STOP" and qv.addressed) or qv.uncertain or qv.intent == "UNCERTAIN":
                            detour_t.cancel()
                            self._clear_midtask_queue()
                            self._speech_frozen = False
                            self.halt()
                            await asyncio.gather(detour_t, return_exceptions=True)
                            msg = "Stopped" if qv.intent == "STOP" else "Paused safely — please confirm whether to stop or continue"
                            await self.hands.status("stopped", msg, self.steps)
                            stop_hit = True
                            break
                        if self._gen != gen0:
                            detour_t.cancel()
                            await asyncio.gather(detour_t, return_exceptions=True)
                            return None, True
                        if q_epoch is None or (q_epoch == self._listen_epoch and (not q_was_on or self.listening)):
                            deferred_items.append(q_item)
                else:
                    await asyncio.wait({detour_t}, timeout=0.03)
        except asyncio.CancelledError:
            detour_t.cancel()
            raise
        if stop_hit:
            return None, True
        if deferred_items:
            rest: list[tuple] = []
            while not self._midtask_q.empty():
                rest.append(self._midtask_q.get_nowait())
            for item in deferred_items + rest:
                self._midtask_q.put_nowait(item)
        try:
            answer = await detour_t
        except asyncio.CancelledError:
            return None, True
        if self._gen != gen0 or self._audio_stopped:
            return None, True
        return answer, False

    async def _handle_midtask_speech(
        self,
        said: str,
        partial_hint: str,
        t_stop: float,
        acoustic_rel_db: float | None = None,
        utt_rms: float = 0.0,
        *,
        gen0: int | None = None,
        listen_epoch: int | None = None,
        listen_was_on: bool = False,
    ) -> None:
        """Classify ambient mid-task speech while desktop actuation stays safely frozen."""
        if not bare_alnum(said):
            return
        if gen0 is None:
            gen0 = self._gen

        def _is_retired(ep: int | None, was_on: bool) -> bool:
            return ep is not None and (ep != self._listen_epoch or (was_on and not self.listening))

        past = "\n".join(f"- User: {p['request']} -> {p['result']}" for p in self.past[-3:])
        cls_tok_m = self._begin_speech_classify(gen0)
        try:
            verdict = await self._classify_utterance(
                said,
                active_task=self.request,
                recent_tasks=past,
                partial_hint=partial_hint,
                awaiting_answer=self.asked,
                acoustic_rel_db=acoustic_rel_db,
            )
        finally:
            self._end_speech_classify(cls_tok_m)
        if self._audio_stopped:
            return
        # Honor STOP/UNCERTAIN across `user_input` yields belonging to THIS task's lineage ONLY
        # (never allowing a delayed Task A STOP to cancel a newer Task C!).
        yield_only_bump = (self._gen != gen0) and (
            self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else False
        )
        if self._gen != gen0 and not yield_only_bump:
            return
        if yield_only_bump and not (
            (verdict.intent == "STOP" and verdict.addressed)
            or verdict.uncertain
            or verdict.intent == "UNCERTAIN"
        ):
            return
        db_note = f", rel_db={acoustic_rel_db:.1f}" if acoustic_rel_db is not None else ""
        self.log(
            f"realtime: mid-task speech {said!r} -> {verdict.intent} "
            f"(addr={verdict.addressed}, uncertain={verdict.uncertain}{db_note})"
        )

        # 1. Ignored backchannel / side-talk / background -> instant zero-hiccup resume!
        if not verdict.addressed or verdict.intent in ("BACKCHANNEL", "SIDE_TALK", "BACKGROUND"):
            return

        if utt_rms > 0:
            self._update_fg_baseline(utt_rms)

        # 2. Uncertain classification -> fail safe by pausing rather than silently resuming risky actuation.
        if verdict.uncertain or verdict.intent == "UNCERTAIN":
            self.log(f"realtime: uncertain mid-task speech {said!r}; pausing safely")
            self._clear_midtask_queue()
            self._speech_frozen = False
            self.halt()
            await self.hands.status("stopped", "Paused safely — please confirm whether to stop or continue", self.steps)
            return

        # 3. Confirmed STOP -> immediately cancel in-flight task and report stopped.
        if verdict.intent == "STOP":
            self._clear_midtask_queue()
            self._speech_frozen = False
            self.halt()
            await self.hands.status("stopped", "Stopped", self.steps)
            return

        # 3b. Listener-session isolation: STOP/UNCERTAIN above always take effect, whereas any
        #     non-STOP correction/detour/switch from a retired listening epoch (or after Live was
        #     turned off) MUST be discarded rather than merged or executed across sessions.
        if _is_retired(listen_epoch, listen_was_on):
            self.log(
                f"realtime: discarding retired-epoch mid-task speech {said!r} "
                f"(epoch={listen_epoch} vs {self._listen_epoch}, listening={self.listening})"
            )
            return

        # 4. INSERT / QUESTION -> keep original task actuation FROZEN, answer the detour/question
        #    FIRST aloud + in status pill from live screen state, THEN resume original task!
        #    If the user repeated the exact same idle question (0 steps executed so far), replace
        #    the older in-flight response cleanly instead of letting two conflicting answers collide.
        if verdict.intent in ("INSERT", "QUESTION"):
            same_q_no_work = (
                verdict.intent == "QUESTION"
                and not self.steps
                and bare_alnum(said) == bare_alnum(self.request)
            )
            if same_q_no_work:
                self.interrupt()
                gen0 = self._gen
            # Race detour answering against any urgent STOP arriving in `_midtask_q` so STOP
            # preempts immediately instead of waiting behind slow detour VLM inference!
            answer, aborted = await self._answer_detour_preemptible(said, past, gen0)
            if aborted or _is_retired(listen_epoch, listen_was_on):
                return
            if not answer:
                self.log(f"realtime: detour answer unavailable for {said!r}; pausing task safely")
                self._clear_midtask_queue()
                self._speech_frozen = False
                self.halt()
                await self.hands.status("stopped", "Could not answer detour question; paused task safely", self.steps)
                return
            self.log(f"realtime: detour answered first ({verdict.intent}): {answer[:120]!r}")
            self.notes.append(f"(Answered detour question '{said}': {answer}; resuming original task)")
            await self.hands.status("done", answer, self.steps)
            asyncio.create_task(self.speak(answer))
            if same_q_no_work:
                self.task_open = False
                self._try_release_audio_gate()
                return
            # Brief readable dwell so the user actually sees the detour answer before the next acting pill.
            await asyncio.sleep(0.35)
            if self._gen != gen0 or self._audio_stopped:
                return
            self._try_release_audio_gate()
            if (not self.exec_task or self.exec_task.done()) and self.task_open and self.request:
                self.exec_task = asyncio.create_task(self._take_over(self.request))
            return

        # 5. CORRECTION / APPEND / UNDO / SWITCH / COMMAND -> drain ALL queued utterances,
        #    preempting on any STOP and MERGING multiple sequential corrections (e.g. price + qty)
        #    instead of letting the later correction overwrite the earlier one!
        #    Track each queued update with its own `(listen_epoch, listen_was_on)` so a listening
        #    toggle mid-drain drops ONLY retired-epoch updates without losing fresh-session ones.
        # Treat explicit SWITCH (or a mid-task COMMAND that explicitly replaces the prior goal)
        # as a clean task switch rather than gluing a stale task onto the new command via `_cut_into`.
        if verdict.intent == "COMMAND" and bool((verdict.replaces_old or "").strip()):
            verdict = TurnVerdict(
                intent="SWITCH",
                addressed=verdict.addressed,
                complete=verdict.complete,
                summary=verdict.summary,
                replaces_old=verdict.replaces_old,
                uncertain=verdict.uncertain,
            )
        updates: list[tuple[str, str, int | None, bool, float]] = [
            (said, verdict.intent, listen_epoch, listen_was_on, t_stop)
        ]
        while True:
            while not self._midtask_q.empty():
                p_item = self._midtask_q.get_nowait()
                if len(p_item) >= 8:
                    p_said, p_part, p_t, p_db, p_rms, p_epoch, p_was_on, p_gen0 = p_item[:8]
                elif len(p_item) >= 7:
                    p_said, p_part, p_t, p_db, p_rms, p_epoch, p_was_on = p_item[:7]
                    p_gen0 = gen0
                elif len(p_item) >= 6:
                    p_said, p_part, p_t, p_db, p_rms, p_epoch = p_item[:6]
                    p_was_on, p_gen0 = False, gen0
                else:
                    p_said, p_part, p_t, p_db, p_rms = p_item[:5]
                    p_epoch, p_was_on, p_gen0 = None, False, gen0
                p_same = self._is_same_task_yield(p_gen0) if hasattr(self, "_is_same_task_yield") else (self._gen == p_gen0)
                if not p_same or not bare_alnum(p_said):
                    continue
                cls_tok_p = self._begin_speech_classify(p_gen0)
                try:
                    pv = await self._classify_utterance(
                        p_said,
                        active_task=self.request,
                        recent_tasks=past,
                        partial_hint=p_part,
                        awaiting_answer=self.asked,
                        acoustic_rel_db=p_db,
                    )
                finally:
                    self._end_speech_classify(cls_tok_p)
                if self._audio_stopped:
                    return
                q_yield_only = (self._gen != gen0) and (
                    self._is_same_task_yield(gen0) if hasattr(self, "_is_same_task_yield") else False
                )
                if self._gen != gen0 and not q_yield_only:
                    return
                if pv.intent == "STOP" and pv.addressed:
                    self._clear_midtask_queue()
                    self._speech_frozen = False
                    self.halt()
                    await self.hands.status("stopped", "Stopped", self.steps)
                    return
                if pv.uncertain or pv.intent == "UNCERTAIN":
                    self._clear_midtask_queue()
                    self._speech_frozen = False
                    self.halt()
                    await self.hands.status("stopped", "Paused safely — please confirm whether to stop or continue", self.steps)
                    return
                if self._gen != gen0:
                    return
                if _is_retired(p_epoch, p_was_on):
                    continue
                if pv.addressed and pv.intent not in ("BACKCHANNEL", "SIDE_TALK", "BACKGROUND"):
                    if p_rms > 0:
                        self._update_fg_baseline(p_rms)
                    if pv.intent == "SWITCH":
                        updates = [(p_said, "SWITCH", p_epoch, p_was_on, p_t)]
                    elif pv.intent in ("QUESTION", "INSERT"):
                        ans, aborted = await self._answer_detour_preemptible(p_said, past, gen0)
                        if aborted:
                            return
                        if ans and not _is_retired(p_epoch, p_was_on):
                            await self.hands.status("done", ans, self.steps)
                            asyncio.create_task(self.speak(ans))
                    else:
                        updates.append((p_said, pv.intent, p_epoch, p_was_on, p_t))
            # NEVER unfreeze `_audio_gate` and start acting while the user is actively speaking
            # OR while a timed-out partial STOP check is still classifying!
            if self.talking or self._pending_timeout_checks > 0 or getattr(self, "_audio_feed_busy", 0) > 0:
                await asyncio.sleep(0.03)
                if self._gen != gen0 or self._audio_stopped:
                    return
                continue
            if self._midtask_q.empty():
                break

        live_updates = [u for u in updates if not _is_retired(u[2], u[3])]
        if not live_updates:
            return

        merged_said = " ; ".join(u[0] for u in live_updates)
        final_intent = "SWITCH" if any(u[1] == "SWITCH" for u in live_updates) else live_updates[-1][1]
        eff_epoch = live_updates[-1][2]
        eff_was_on = live_updates[-1][3]
        t_stop = live_updates[-1][4]
        old_req = self.request
        prev_steps = list(self.steps)
        prev_notes = list(self.notes)
        prev_memo = self.memo
        prev_risky = self.did_risky
        prev_unmet = dict(self.unmet)
        prev_ledger = self._edit_ledger.clone() if getattr(self, "_edit_ledger", None) is not None else None
        prev_focus = (getattr(self, "_focus_slot", ("init", 0)), int(getattr(self, "_focus_gen", 0)))
        self._speech_frozen = False
        self.interrupt()
        new_gen = self._gen
        if self._can_release_audio_gate():
            self._audio_gate.set()
        self.said = merged_said
        mode_map = {
            "SWITCH": "switch",
            "APPEND": "append",
            "INSERT": "insert",
            "UNDO": "undo",
        }
        self.belief.revise_task(merged_said, mode=mode_map.get(str(final_intent).upper(), "correction"))
        if final_intent == "SWITCH":
            # Immediately retire superseded Task A before routing B so neither pointer drift
            # nor reconnect resume can revive Task A during B routing!
            if hasattr(self, "_retire_active_task"):
                self._retire_active_task()
            # Fast-route direct app/site switches under generation lock.
            await self._route_and_submit(
                merged_said,
                t_stop,
                gen=new_gen,
                expected_listen_epoch=eff_epoch,
                expected_listen_was_on=eff_was_on,
            )
            return
        new_goal = self._cut_into(old_req, merged_said)
        carry_note = (
            f"(Mid-task update applied: '{merged_said}'. Already completed steps before update: "
            f"{'; '.join(prev_steps[-8:]) or 'none'}. Do not duplicate already-finished steps; honor all original constraints unless superseded.)"
        )
        await self._submit_text(
            new_goal,
            t_stop,
            show=merged_said,
            by_voice=True,
            expected_gen=new_gen,
            expected_listen_epoch=eff_epoch,
            expected_listen_was_on=eff_was_on,
            carry_steps=prev_steps,
            carry_notes=prev_notes[-8:] + [carry_note],
            carry_memo=prev_memo,
            carry_risky=prev_risky,
            carry_unmet=prev_unmet,
            carry_ledger=prev_ledger,
            carry_focus=prev_focus,
        )

    async def _answer_detour_now(self, question: str) -> str:
        """Fast single-turn visual+text answer for mid-task INSERT/QUESTION detours."""
        obs = self.obs
        if not obs or not obs.get("screenshot") or (time.perf_counter() - self.obs_at) > 2.5:
            try:
                obs = await self._observe_safely(shot_px=1024, quality=0.6)
            except Exception:
                obs = self.obs or {}
        shot = (obs or {}).get("screenshot")
        from .agent import fmt_obs

        screen_txt = fmt_obs(obs or {}, shot, limit_chars=4500)
        belief_txt = self.belief.snapshot() if hasattr(self, "belief") else ""
        prompt = (
            "You are Glide, a full-duplex voice+vision macOS desktop assistant WITH live microphone ASR and TTS. "
            "Answer the user's urgent side question in ONE concise, direct spoken sentence in the user's language "
            "(if they ask whether you can hear them, confirm warmly that you CAN hear them — never claim you lack a microphone; "
            "for progress questions use the live belief state below; for screen questions use ONLY facts visible below). "
            "Return JSON: {\"answer\": \"...\"}\n\n"
            + (f"Live belief state:\n{belief_txt}\n\n" if belief_txt else "")
            + f"Current screen:\n{screen_txt}\n\nUser question/detour: {question}"
        )
        content: list[dict] = [{"type": "text", "text": prompt}]
        if shot and shot.get("image"):
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}})
        for client in (self.vision, self.checker):
            try:
                obj = await client.json([{"role": "user", "content": content}], max_tokens=220)
                ans = str(obj.get("answer") or obj.get("say") or "").strip()
                if ans:
                    return ans
            except Exception as exc:
                self.log(f"realtime: detour answer attempt failed ({client.spec.get('model')}): {exc}")
        return ""

    async def _submit_text(
        self,
        text: str,
        t: float,
        show: str = "",
        *,
        initial_obs: dict | None = None,
        by_voice: bool = False,
        expected_gen: int | None = None,
        expected_listen_epoch: int | None = None,
        expected_listen_was_on: bool = False,
        carry_steps: list[str] | None = None,
        carry_notes: list[str] | None = None,
        carry_memo: str = "",
        carry_risky: bool = False,
        carry_unmet: dict | None = None,
        carry_ledger: object | None = None,
        carry_focus: tuple[tuple, int] | None = None,
    ) -> None:
        self.unjudged = False
        # Only retire open speech when starting a fresh direct submission without prior `submit()`
        # retirement; during a routing-to-execution handoff (`expected_gen is not None`), any active
        # speech/STOP check belongs to THIS task and MUST remain gated and intact!
        if expected_gen is None:
            self._retire_open_speech_for_new_task()
        await super()._submit_text(
            text,
            t,
            show,
            initial_obs=initial_obs,
            by_voice=by_voice,
            expected_gen=expected_gen,
            expected_listen_epoch=expected_listen_epoch,
            expected_listen_was_on=expected_listen_was_on,
            carry_steps=carry_steps,
            carry_notes=carry_notes,
            carry_memo=carry_memo,
            carry_risky=carry_risky,
            carry_unmet=carry_unmet,
            carry_ledger=carry_ledger,
            carry_focus=carry_focus,
        )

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
        acoustic_rel_db: float | None = None,
    ) -> TurnVerdict:
        verdict = await self.semantic_gate.classify_turn(
            said,
            active_task=active_task,
            recent_tasks=recent_tasks,
            last_spoken=self._recent_last_said(),
            last_reply=self.last_said,
            partial_hint=partial_hint or self.so_far,
            page_title=self._current_page_title(),
            acoustic_rel_db=acoustic_rel_db,
            awaiting_answer=awaiting_answer,
        )
        self.log(f"realtime: {said!r} -> {verdict.intent} ({self.checker.last_ms:.0f} ms)")
        return verdict

    async def _classify_and_route_utterance(
        self,
        said: str,
        *,
        active_task: str = "",
        recent_tasks: str = "",
        partial_hint: str = "",
        awaiting_answer: bool = False,
        front_app: str = "",
    ) -> TurnRoute:
        """Single-call unified voice classification + fast routing (cuts voice TTFA in half)."""
        rel_db = getattr(self, "_last_utt_rel_db", None)
        res = await self.semantic_gate.classify_and_route(
            said,
            active_task=active_task,
            recent_tasks=recent_tasks,
            last_spoken=self._recent_last_said(),
            last_reply=self.last_said,
            partial_hint=partial_hint or self.so_far,
            page_title=self._current_page_title(),
            acoustic_rel_db=rel_db,
            awaiting_answer=awaiting_answer,
            installed_apps=self.installed,
            front_app=front_app,
        )
        if res.verdict.addressed and res.verdict.intent in ("COMMAND", "QUESTION", "SWITCH") and getattr(self, "_last_utt_rms", 0.0) > 0:
            self._update_fg_baseline(self._last_utt_rms)
        self.log(f"realtime: voice unified {said!r} -> {res.verdict.intent}/{res.route.mode} ({self.checker.last_ms:.0f} ms)")
        return res

    async def _decide(self) -> None:
        if self.unjudged:
            self.unjudged = False
            pre = getattr(self, "_preclassified", None)
            pre_txt = getattr(self, "_preclassified_text", "")
            self._preclassified = None
            self._preclassified_text = ""
            if pre is not None and pre[0] == self.turn and pre_txt == bare_alnum(self.said or self.request):
                kind = pre[1].legacy_kind
            else:
                doing = (self.set_aside or {}).get("request")
                past = "\n".join(f"- User: {p['request']} -> {p['result']}" for p in self.past[-3:])
                verdict = await self._classify_utterance(
                    self.said or self.request,
                    active_task=str(doing or ""),
                    recent_tasks=past,
                    partial_hint=self.so_far,
                    awaiting_answer=self.asked,
                )
                kind = verdict.legacy_kind
            if kind == "stop":
                self.halt()
                await self.hands.status("stopped", "Stopped", self.steps)
                return
            if kind == "chat":
                await self._not_for_us()
                return
        self.set_aside = None
        await self._take_over(self.request)


def front(cfg: dict, *a, **k) -> RealtimeFront:
    from .minicpm_realtime import MiniCPMRealtimeFront, is_minicpm_realtime

    if is_minicpm_realtime(cfg.get("realtime")):
        return MiniCPMRealtimeFront(cfg, *a, **k)
    if not cfg["realtime"].get("model"):
        return CaptionFront(cfg, *a, **k)
    from .gemini_live import GeminiLiveFront, is_gemini_live

    if is_gemini_live(cfg["realtime"]):
        return GeminiLiveFront(cfg, *a, **k)
    return RealtimeFront(cfg, *a, **k)
