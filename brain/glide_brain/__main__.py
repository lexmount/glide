"""glide_brain serve        run under Glide.app (JSON lines on stdin)
glide_brain task "..."   run one task against a running Glide.app
glide_brain run ...      run one headless task (Linux X11 or macOS) with full synthesis stack
glide_brain observe      print what the planner would see now
glide_brain hotwords     print the dynamic words speech recognition is told to expect
glide_brain check        check keys, models, speech recognition and Glide.app permissions"""

from __future__ import annotations

from array import array
import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from . import config
from .agent import Agent, fmt_obs
from .asr import REFUSED, Listener, Utterance, _same_utterance_text, _words as _asr_words, refused
from .captions import CaptionFront, front as make_front
from .hands import Hands, make_hands
from .lexicon import Lexicon
from .llm import LLM
from .realtime import UNREACHABLE, RealtimeFront, unreachable
from .text_utils import bare_alnum

END_S = 2.4
NOTHING_S = 8.0
PAUSE_TIMEOUT_S = 8
BAD_CONF = 78


def _pcm_has_energy(pcm: bytes, threshold: float = 0.002) -> bool:
    """True when a 16-bit PCM chunk carries acoustic energy above digital silence / mic floor."""
    if len(pcm) < 2 or not any(pcm):
        return False
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if sys.byteorder == "big":
        samples.byteswap()
    n = len(samples)
    if not n:
        return False
    rms = (sum(s * s for s in samples) / n) ** 0.5 / 32768.0
    return rms >= threshold


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


async def serve() -> None:
    hands = Hands()
    try:
        cfg = config.fit(config.load())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        why = f"Invalid config file: {exc if isinstance(exc, ValueError) else f'{type(exc).__name__} {exc}'}"
        log(why)
        await hands.setup({"error": why, "conf": str(config.CONF_PATH), "managed": config.CONF_PATH not in config.conf_files()})
        sys.exit(BAD_CONF)
    await hands.setup(cfg["setup"])
    no_voice = config.why_off(cfg, "voice")
    for what, keys in cfg["off"].items():
        log(f"{what}: off, no {', '.join(keys)}")
    lexicon = Lexicon(contact_cmd=str((cfg.get("lexicon") or {}).get("contact_cmd") or ""))
    agent = Agent(cfg, hands, log, lexicon)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    running: asyncio.Task | None = None
    utt: Utterance | None = None
    listener: Listener | None = None
    front: RealtimeFront | None = None
    caption = ""
    resume_later: asyncio.Handle | None = None
    t_speech = 0.0
    t_listen = 0.0
    stop_epoch = 0
    listen_epoch = 0
    ptt_in_flight = 0
    heard_seq = 0
    live_seq: int | None = None
    live_replay_seq: int | None = None
    min_valid_seq = 0
    hard_min_seq = 0
    last_ptt_seq = 0
    arrival_seq = 0
    pending_judges = 0
    pending_commands: list[tuple[int, int, int | None, str]] = []
    pending_arrivals: list[int] = []
    max_live_arr_by_orig: dict[int, int] = {}
    max_live_arr_by_slot: dict[tuple[int, tuple], int] = {}
    live_command_ends: dict[int, tuple[int, int]] = {}
    live_command_seqs: set[int] = set()
    live_orig_seq: dict[int, int] = {}
    live_slot_key: dict[int, tuple[int, tuple]] = {}
    slot_last_words: dict[tuple[int, tuple], list[str]] = {}
    completed_slots: set[tuple[int, tuple]] = set()
    dispatched_live: tuple[int, int, int] | None = None
    dispatched_slot: tuple[tuple[int, tuple], int] | None = None

    def _mark_dispatched_acted() -> None:
        if dispatched_slot is not None and running is not None and running is asyncio.current_task():
            completed_slots.add(dispatched_slot[0])

    agent.on_acted = _mark_dispatched_acted
    pressed: asyncio.TimerHandle | None = None
    ending: asyncio.Task | None = None  # noqa: F841
    asyncio.create_task(lexicon.refresh_contacts(log))
    def _reset_listener_on_halt() -> bool:
        if listener:
            listener.reset_stream()
            return True
        return False

    if cfg["realtime"].get("enabled"):
        front = make_front(cfg, hands, log, lexicon, caption=lambda: caption)
        front._on_halt = _reset_listener_on_halt
        front.start()
    native_audio = bool(front and getattr(front, "native_audio_input", False))
    if native_audio:
        log(f"brain ready: models {cfg['models']}, native full-duplex omni {cfg['realtime']['model']} (no external ASR/TTS)")
    else:
        log(
            f"brain ready: models {cfg['models']}, planner {cfg['planner']['model']}, vision {cfg['vision']['model']}, "
            f"precise {cfg['precise']['model']}, asr {cfg['asr']['resource']}"
        )

    def busy() -> bool:
        return bool(running and not running.done())

    def _legacy_speech_busy() -> bool:
        return (
            pending_judges > 0
            or ptt_in_flight > 0
            or utt is not None
            or bool(listener and listener.speech_pending)
        )

    def _flush_legacy_commands() -> bool:
        nonlocal min_valid_seq, hard_min_seq, live_seq, dispatched_live, dispatched_slot
        if not pending_commands or _legacy_speech_busy():
            return False
        paired = list(zip(pending_commands, pending_arrivals)) if len(pending_arrivals) == len(pending_commands) else [
            (c, i) for i, c in enumerate(pending_commands)
        ]
        valid = [
            (seq, arr, txt) for (seq, ep, lep, txt), arr in paired
            if ep == stop_epoch
            and live_orig_seq.get(seq, seq) > hard_min_seq
            and (lep is None or lep == listen_epoch)
            and (live_slot_key.get(arr) is None or arr >= max_live_arr_by_slot.get(live_slot_key[arr], 0))
        ]
        pending_commands.clear()
        pending_arrivals.clear()
        if valid:
            valid.sort(key=lambda item: (item[0], item[1]))
            chosen_seq, chosen_arr, chosen_txt = valid[-1]
            if chosen_seq > min_valid_seq:
                min_valid_seq = chosen_seq
            is_live_cmd = chosen_seq in live_command_seqs
            live_command_seqs.discard(chosen_seq)
            phys_chosen = live_orig_seq.pop(chosen_seq, chosen_seq)
            chosen_slot = live_slot_key.pop(chosen_arr, None)
            if is_live_cmd:
                # A Live dispatch supersedes strictly older physical captures (< phys_chosen)
                # without blocking 2nd/3rd/Nth same-stream revisions or post-drop replays!
                if phys_chosen - 1 > hard_min_seq:
                    hard_min_seq = phys_chosen - 1
            else:
                if chosen_seq > hard_min_seq:
                    hard_min_seq = chosen_seq
            info = live_command_ends.pop(chosen_seq, None)
            dispatched_live = (chosen_seq, info[0], info[1]) if info is not None else None
            live_seq = None
            slot_to_bind = chosen_slot if (is_live_cmd and chosen_slot is not None) else None
            start_task(chosen_txt, slot_id=slot_to_bind)
            dispatched_slot = (slot_to_bind, chosen_arr) if slot_to_bind is not None else None
            return True
        return False

    def resume() -> None:
        nonlocal resume_later
        if resume_later:
            resume_later.cancel()
            resume_later = None
        if not _legacy_speech_busy():
            if _flush_legacy_commands():
                return
            agent.gate.set()

    def pause(*, for_ptt: bool = False) -> None:
        nonlocal resume_later, t_speech, heard_seq, live_seq
        t_speech = time.perf_counter()
        if (
            not for_ptt
            and live_seq is None
            and listener is not None
            and listener.stream is not None
            and (
                not getattr(listener.stream, "_seq_spans", None)
                or getattr(listener.stream, "_fed_bytes", 0) == 0
            )
        ):
            heard_seq += 1
            live_seq = heard_seq
            if hasattr(listener.stream, "record_seq"):
                listener.stream.record_seq(0, live_seq)
        if busy() and agent.gate.is_set():
            agent.gate.clear()
            log("paused: user is talking")
        if resume_later:
            resume_later.cancel()
            resume_later = None
        # Never auto-resume a paused legacy task while push-to-talk is held or waiting on ASR finalization!
        if not for_ptt and ptt_in_flight == 0:
            resume_later = loop.call_later(PAUSE_TIMEOUT_S, resume)

    def start_task(text: str, *, slot_id: tuple[int, tuple] | None = None) -> None:
        nonlocal running, resume_later, dispatched_slot
        dispatched_slot = None
        if busy():
            running.cancel()
            log("interrupted by new request")
        if resume_later:
            resume_later.cancel()
            resume_later = None
        if not _legacy_speech_busy():
            agent.gate.set()
        lexicon.remember(text)
        log(f"task: {text}")
        if slot_id is not None:
            def _on_slot_acted(_s=slot_id) -> None:
                completed_slots.add(_s)
            running = asyncio.create_task(agent.run(text, on_acted=_on_slot_acted))
        else:
            running = asyncio.create_task(agent.run(text))

    def stop_task() -> None:
        nonlocal stop_epoch, live_seq, live_replay_seq, dispatched_live, dispatched_slot
        stop_epoch += 1
        live_seq = None
        live_replay_seq = None
        dispatched_live = None
        dispatched_slot = None
        pending_commands.clear()
        pending_arrivals.clear()
        max_live_arr_by_orig.clear()
        max_live_arr_by_slot.clear()
        live_command_ends.clear()
        live_command_seqs.clear()
        live_orig_seq.clear()
        live_slot_key.clear()
        slot_last_words.clear()
        completed_slots.clear()
        if listener:
            listener.reset_stream()
        if busy():
            running.cancel()
        resume()
        asyncio.create_task(hands.status("stopped", "Stopped"))

    def stamp_live_replay() -> None:
        nonlocal live_seq, live_replay_seq
        # Separate post-replay audio into a fresh capture sequence so pre-drop replay spans
        # and post-replay fresh speech have strictly ordered capture provenance!
        live_replay_seq = live_seq
        live_seq = None

    def speech_settled() -> None:
        nonlocal live_seq, live_replay_seq
        live_seq = None
        live_replay_seq = None
        resume()

    def speech_lost(cutoff_seq: int | None = None) -> None:
        nonlocal min_valid_seq, hard_min_seq, live_seq, live_replay_seq, dispatched_live, dispatched_slot
        if cutoff_seq is None and listener is not None:
            cutoff_seq = getattr(listener, "last_lost_cutoff", None)
        cut = heard_seq if cutoff_seq is None else int(cutoff_seq)
        if live_seq is not None and live_seq <= cut:
            live_seq = None
        live_replay_seq = None
        dispatched_live = None
        dispatched_slot = None
        if cut > min_valid_seq:
            min_valid_seq = cut
        if cut > hard_min_seq:
            hard_min_seq = cut
        kept = [
            (c, a)
            for c, a in (
                zip(pending_commands, pending_arrivals)
                if len(pending_arrivals) == len(pending_commands)
                else ((c, i) for i, c in enumerate(pending_commands))
            )
            if c[0] > hard_min_seq
        ]
        pending_commands[:] = [c for c, _ in kept]
        pending_arrivals[:] = [a for _, a in kept]
        if busy():
            running.cancel()
            log("listener: unresolved speech lost on reconnect; cancelled paused task safely")
        resume()

    def ignore() -> None:
        resume()
        if not busy():
            asyncio.create_task(hands.status("idle", "Listening" if listener else ""))

    def heard(text: str, how: str, *, epoch: int | None = None, l_epoch: int | None = None, seq: int | None = None) -> None:
        nonlocal heard_seq, live_seq, live_replay_seq, pending_judges, dispatched_live, dispatched_slot, arrival_seq
        log(f"heard ({how}, {(time.perf_counter() - t_speech) * 1000:.0f} ms after speech start): {text!r}")
        live_st: int | None = None
        live_et: int | None = None
        is_slot_rev = False
        slot_id: tuple[int, tuple] | None = None
        covered_slot_ids: tuple[tuple[int, tuple], ...] = ()
        cur_s = listener.stream if (how == "listening" and listener) else None
        if how == "listening" and seq is None:
            if cur_s is not None:
                live_st = getattr(cur_s, "_last_final_start_ms", None)
                live_et = getattr(cur_s, "_last_final_end_ms", None)
                is_slot_rev = bool(getattr(cur_s, "_last_final_is_slot_rev", False))
                raw_slot = getattr(cur_s, "_last_final_slot_key", None)
                if raw_slot is not None:
                    slot_id = (id(cur_s), raw_slot)
                raw_cov = getattr(cur_s, "_last_final_covered_slots", ()) or ()
                cov_list: list[tuple[int, tuple]] = []
                if slot_id is not None:
                    cov_list.append(slot_id)
                for c_sk in raw_cov:
                    if c_sk is not None:
                        c_sid = (id(cur_s), c_sk)
                        if c_sid not in cov_list:
                            cov_list.append(c_sid)
                covered_slot_ids = tuple(cov_list)
                pre_part = str(getattr(cur_s, "pre_drop_partial", "") or "")
                pre_sq = getattr(cur_s, "pre_drop_seq", None)
                if (
                    live_st is None
                    and live_et is None
                    and pre_part
                    and pre_sq is not None
                    and _same_utterance_text(pre_part, text)
                    and not (hasattr(cur_s, "_has_post_drop_speech_burst") and cur_s._has_post_drop_speech_burst())
                ):
                    seq = pre_sq
                elif hasattr(cur_s, "seq_at_ms"):
                    seq = cur_s.seq_at_ms(live_st, live_et)
            live_seq = None
            live_replay_seq = None
        if not bare_alnum(text):
            if how == "listening" and is_slot_rev and slot_id is not None:
                arrival_seq += 1
                arr_nv = arrival_seq
                if arr_nv > max_live_arr_by_slot.get(slot_id, 0):
                    max_live_arr_by_slot[slot_id] = arr_nv
                slot_last_words.pop(slot_id, None)
                kept = [
                    (c, a)
                    for c, a in (
                        zip(pending_commands, pending_arrivals)
                        if len(pending_arrivals) == len(pending_commands)
                        else ((c, i) for i, c in enumerate(pending_commands))
                    )
                    if not (live_slot_key.get(a) == slot_id and a < arr_nv)
                ]
                pending_commands[:] = [c for c, _ in kept]
                pending_arrivals[:] = [a for _, a in kept]
                if busy() and dispatched_slot is not None and dispatched_slot[0] == slot_id and dispatched_slot[1] < arr_nv:
                    if not agent.in_flight_act.is_set():
                        completed_slots.add(slot_id)
                    dispatched_slot = None
                    running.cancel()
                    log("heard: same-interval revision became nonverbal; cancelled superseded task")
            return ignore()
        cur_slot_words = _asr_words(text) if (how == "listening" and slot_id is not None) else []
        if how == "listening" and slot_id is not None and is_slot_rev and cur_slot_words and slot_last_words.get(slot_id) == cur_slot_words:
            log(f"heard: ignored cosmetic casing/punctuation revision of slot {slot_id}: {text!r}")
            return ignore()
        ep = stop_epoch if epoch is None else epoch
        if seq is None:
            heard_seq += 1
            seq = heard_seq
        orig_seq = seq
        if (
            how == "listening"
            and orig_seq <= min_valid_seq
            and orig_seq > hard_min_seq
            and ptt_in_flight == 0
            and utt is None
            and orig_seq > last_ptt_seq
        ):
            # No hard barrier or PTT intervened after an earlier Live command:
            # 2nd/3rd/Nth same-stream revisions, overlapping follow-ups, end-only finals,
            # and post-drop replays remain valid while keeping `orig_seq` as the physical capture seq!
            heard_seq += 1
            seq = heard_seq
        if ep != stop_epoch or orig_seq <= hard_min_seq or (how != "listening" and seq <= min_valid_seq) or (l_epoch is not None and l_epoch != listen_epoch):
            log(f"heard: discarded stale/superseded transcript {text!r} (seq={orig_seq} <= {min_valid_seq})")
            if not _legacy_speech_busy():
                resume()
            return
        arrival_seq += 1
        arr = arrival_seq
        if how == "listening":
            live_command_seqs.add(seq)
            live_orig_seq[seq] = orig_seq
            if slot_id is not None:
                live_slot_key[arr] = slot_id
                if cur_slot_words:
                    slot_last_words[slot_id] = cur_slot_words
            if cur_s is not None and live_et is not None and live_et > 0:
                live_command_ends[seq] = (id(cur_s), int(live_et))
        if busy() and agent.gate.is_set():
            agent.gate.clear()
        pending_judges += 1
        asyncio.create_task(
            judge(
                text,
                direct=(how == "push to talk"),
                epoch=ep,
                l_epoch=l_epoch,
                seq=seq,
                orig_seq=orig_seq,
                arr=arr,
                is_slot_rev=is_slot_rev,
                slot_id=slot_id,
                covered_slot_ids=covered_slot_ids,
            )
        )

    async def judge(
        text: str,
        *,
        direct: bool = False,
        epoch: int = 0,
        l_epoch: int | None = None,
        seq: int = 0,
        orig_seq: int | None = None,
        arr: int = 0,
        is_slot_rev: bool = False,
        slot_id: tuple[int, tuple] | None = None,
        covered_slot_ids: tuple[tuple[int, tuple], ...] = (),
    ) -> None:
        nonlocal pending_judges, min_valid_seq, hard_min_seq, dispatched_slot
        ignored_chat = False
        phys_seq = seq if orig_seq is None else orig_seq
        try:
            t = time.perf_counter()
            kind = await agent.intent(text, agent.history[-1]["task"] if busy() and agent.history else None)
            if epoch != stop_epoch or phys_seq <= hard_min_seq or (direct and seq <= min_valid_seq) or (l_epoch is not None and l_epoch != listen_epoch):
                log(f"intent: discarded stale post-stop/post-listen transcript {text!r}")
                return
            log(f"intent: {kind} ({(time.perf_counter() - t) * 1000:.0f} ms)")
            if kind == "stop":
                if seq > min_valid_seq:
                    min_valid_seq = seq
                if phys_seq > hard_min_seq:
                    hard_min_seq = phys_seq
                stop_task()
                return
            if kind == "chat" and not direct:
                if is_slot_rev and slot_id is not None:
                    # An in-place revision of the exact same ASR interval to unaddressed speech
                    # invalidates any earlier draft command from that same interval, while leaving
                    # separate segments untouched.
                    if arr > max_live_arr_by_slot.get(slot_id, 0):
                        max_live_arr_by_slot[slot_id] = arr
                    kept = [
                        (c, a)
                        for c, a in (
                            zip(pending_commands, pending_arrivals)
                            if len(pending_arrivals) == len(pending_commands)
                            else ((c, i) for i, c in enumerate(pending_commands))
                        )
                        if not (live_slot_key.get(a) == slot_id and a < arr)
                    ]
                    pending_commands[:] = [c for c, _ in kept]
                    pending_arrivals[:] = [a for _, a in kept]
                    if busy() and dispatched_slot is not None and dispatched_slot[0] == slot_id and dispatched_slot[1] < arr:
                        if not agent.in_flight_act.is_set():
                            await agent.in_flight_act.wait()
                            if epoch != stop_epoch or phys_seq <= hard_min_seq or (l_epoch is not None and l_epoch != listen_epoch):
                                log(f"intent: discarded stale post-stop/post-listen transcript {text!r}")
                                return
                        if busy() and dispatched_slot is not None and dispatched_slot[0] == slot_id and dispatched_slot[1] < arr:
                            dispatched_slot = None
                            running.cancel()
                            log(f"intent: same-interval revision became unaddressed chat {text!r}; cancelled superseded task")
                ignored_chat = True
                return
            # A newer physical capture supersedes strictly older physical captures (< phys_seq);
            # within the same physical capture `phys_seq` (or revised slot `slot_id`), monotonic `arr`
            # guarantees newer revisions ALWAYS win even if an older intent judgment finishes later!
            # Wait for any already-dispatched in-flight substantive native action of the SAME slot
            # so a revision arriving between native key-down and HTTP receipt never cancels and re-runs it.
            eff_slots = covered_slot_ids or ((slot_id,) if slot_id is not None else ())
            if (
                not direct
                and is_slot_rev
                and eff_slots
                and busy()
                and dispatched_slot is not None
                and dispatched_slot[0] in eff_slots
                and not agent.in_flight_act.is_set()
            ):
                await agent.in_flight_act.wait()
                if epoch != stop_epoch or phys_seq <= hard_min_seq or (l_epoch is not None and l_epoch != listen_epoch):
                    log(f"intent: discarded stale post-stop/post-listen transcript {text!r}")
                    return
            if not direct and is_slot_rev and eff_slots and any(sid in completed_slots for sid in eff_slots):
                log(f"intent: ignored post-action same-interval wording revision of slot {slot_id}: {text!r}")
                ignored_chat = True
                return
            if not direct and (
                arr < max_live_arr_by_orig.get(phys_seq, 0)
                or (slot_id is not None and arr < max_live_arr_by_slot.get(slot_id, 0))
            ):
                log(f"intent: discarded superseded earlier revision {text!r} (arr={arr})")
                return
            if not direct and arr > max_live_arr_by_orig.get(phys_seq, 0):
                max_live_arr_by_orig[phys_seq] = arr
            if not direct and slot_id is not None and arr > max_live_arr_by_slot.get(slot_id, 0):
                max_live_arr_by_slot[slot_id] = arr
            if seq - 1 > min_valid_seq:
                min_valid_seq = seq - 1
            if phys_seq - 1 > hard_min_seq:
                hard_min_seq = phys_seq - 1
            pending_commands.append((seq, epoch, l_epoch, text))
            pending_arrivals.append(arr)
        finally:
            pending_judges = max(0, pending_judges - 1)
            if ignored_chat and not pending_commands and not _legacy_speech_busy():
                ignore()
            elif not _legacy_speech_busy():
                resume()

    def partial(text: str) -> None:
        asyncio.create_task(hands.status("listening", text or "…"))

    async def until_said(u: Utterance) -> None:
        said, since = "", time.perf_counter()
        while u is utt:
            await asyncio.sleep(0.08)
            if u.text != said:
                said, since = u.text, time.perf_counter()
            if u.error or time.perf_counter() - since > (END_S if said else NOTHING_S):
                await hands.call("/talked")
                return

    async def push_to_talk_done(u: Utterance, ptt_epoch: int) -> None:
        nonlocal ptt_in_flight, min_valid_seq, hard_min_seq
        decremented = False

        def _done_ptt() -> None:
            nonlocal ptt_in_flight, decremented
            if not decremented:
                decremented = True
                ptt_in_flight = max(0, ptt_in_flight - 1)

        try:
            t = time.perf_counter()
            text = await u.finish()
            log(f"push to talk: final {(time.perf_counter() - t) * 1000:.0f} ms after release {u.error or ''}")
            if (front and getattr(front, "_halt_epoch", 0) != ptt_epoch) or (not front and stop_epoch != ptt_epoch):
                log(f"push to talk: discarded stale post-halt transcript {text!r}")
                _done_ptt()
                return
            if u.error:
                # Never dispatch errored/truncated transcripts to planning or silently resume interrupted work!
                if front:
                    front.set_aside = None
                else:
                    err_seq = int(getattr(u, "_ptt_seq", 0))
                    if err_seq > min_valid_seq:
                        min_valid_seq = err_seq
                    if err_seq > hard_min_seq:
                        hard_min_seq = err_seq
                    kept = [
                        (c, a)
                        for c, a in (
                            zip(pending_commands, pending_arrivals)
                            if len(pending_arrivals) == len(pending_commands)
                            else ((c, i) for i, c in enumerate(pending_commands))
                        )
                        if c[0] > hard_min_seq
                    ]
                    pending_commands[:] = [c for c, _ in kept]
                    pending_arrivals[:] = [a for _, a in kept]
                    if busy():
                        running.cancel()
                        log("push to talk: ASR error cancelled paused task safely")
                _done_ptt()
                resume()
                await hands.status(
                    "error",
                    REFUSED if refused(u.error) else UNREACHABLE if unreachable(u.error or "") else u.error,
                )
                return
            if front:
                log(f"heard (push to talk): {text!r}")
                going = front.set_aside is not None
                _done_ptt()
                await front.key_up(text)
                if text or going:
                    return
            elif text:
                _done_ptt()
                return heard(text, "push to talk", epoch=ptt_epoch, seq=getattr(u, "_ptt_seq", None))
            else:
                _done_ptt()
                resume()
            if not text:
                await hands.status(
                    "error",
                    "Didn't catch that, please repeat",
                )
        finally:
            _done_ptt()
            if not _legacy_speech_busy():
                resume()

    def caption_final(text: str, src: Listener | None = None) -> None:
        nonlocal caption
        if listener is None or (src is not None and src is not listener):
            return
        caption = text
        lexicon.remember(text)
        log(f"heard (caption): {text!r}")
        if front and (len(bare_alnum(text)) > 1 or isinstance(front, CaptionFront)):
            front.heard(text)

    def caption_partial(text: str, src: Listener | None = None) -> None:
        nonlocal caption
        if listener is None or (src is not None and src is not listener):
            return
        caption = text
        asyncio.create_task(hands.status("listening", text or "…"))
        if front:
            front.partial(text)

    async def voice_refused() -> None:
        try:
            await hands.call("/listen", {"on": False})
        except Exception:  # noqa: BLE001
            pass
        await hands.status("error", REFUSED, [])

    async def listen_on() -> None:
        nonlocal listener, front, t_listen
        if native_audio and front is not None:
            if front.listening:
                return
            if hasattr(front, "on_listen_on"):
                front.on_listen_on()
            else:
                front.listening = True
            t_listen = time.perf_counter()
            log(f"always listening: on (native omni {cfg['realtime']['model']})")
            return
        if listener:
            return
        try:
            lexicon.see(await hands.observe())
        except Exception:  # noqa: BLE001
            pass
        await lexicon.refresh_contacts(log)
        if front:
            front.listening = True
            new_l: Listener | None = None
            new_l = Listener(
                cfg, lexicon.corpus, on_speech=lambda: None,
                on_partial=lambda t: caption_partial(t, new_l),
                on_final=lambda t: caption_final(t, new_l),
                log=log, on_refused=lambda: asyncio.create_task(voice_refused()),
            )
            listener = new_l
        else:
            cur_l_epoch = listen_epoch
            new_l = None
            new_l = Listener(
                cfg, lexicon.corpus, on_speech=pause, on_partial=partial,
                on_final=lambda t: (listener is new_l) and heard(t, "listening", epoch=stop_epoch, l_epoch=cur_l_epoch), log=log,
                on_refused=lambda: asyncio.create_task(voice_refused()),
            )
            new_l.on_settled = speech_settled
            new_l.on_speech_lost = speech_lost
            new_l.on_replay_queued = stamp_live_replay
            listener = new_l
        listener.start()
        t_listen = time.perf_counter()
        log(f"always listening: on ({'realtime ' + (cfg['realtime']['model'] or 'SemanticGate') if front else 'asr + planner'})")

    async def rest_when_unused() -> None:
        wait = float(cfg["realtime"].get("listen_idle_s", 120))
        while wait and front:
            await asyncio.sleep(min(5, wait / 4))
            is_busy = front.task_open or front.set_aside or front.speaking or (front.exec_task and not front.exec_task.done())
            active_listen = front.listening if native_audio else bool(listener)
            if active_listen and not is_busy and time.perf_counter() - max(t_listen, front.t_served) > wait:
                log(f"always listening: idle {wait:.0f} s, pausing")
                try:
                    await hands.call("/listen", {"on": False})
                    await hands.status("idle", "")
                    await hands.note("")
                except Exception:  # noqa: BLE001
                    pass

    resting = asyncio.create_task(rest_when_unused())  # noqa: F841
    while line := await reader.readline():
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "audio":
            pcm = base64.b64decode(msg["pcm"])
            if native_audio and front is not None:
                front.feed(pcm)
            elif utt:
                utt.feed(pcm)
            elif listener:
                tts_muted = bool(front and front.speaking and not cfg["realtime"].get("barge_in", False))
                # Keep ASR socket fed with silence during TTS instead of starving it (avoids 45000081 timeout)
                # and avoid calibrating foreground mic RMS on Glide's own speaker playback.
                if not front:
                    if _pcm_has_energy(pcm):
                        if live_seq is None:
                            heard_seq += 1
                            live_seq = heard_seq
                        listener.feed(pcm, seq=live_seq)
                    else:
                        live_seq = None
                        listener.feed(pcm, seq=0)
                else:
                    listener.feed(b"\x00" * len(pcm) if tts_muted else pcm)
                    if not tts_muted:
                        front.feed(pcm)
        elif kind == "ptt_down" and no_voice:
            await hands.status("error", no_voice, [])
        elif kind == "ptt_down" and native_audio and front is not None:
            try:
                front.key_down(by_click=bool(msg.get("click")))
            except TypeError:
                front.key_down()
        elif kind == "ptt_up" and native_audio and front is not None:
            asyncio.create_task(front.key_up())
        elif kind == "ptt_cancel" and native_audio and front is not None:
            if hasattr(front, "ptt_cancel"):
                front.ptt_cancel()
        elif kind == "barge_in" and front is not None:
            front.hush()
        elif kind == "ptt_down":
            if utt:
                utt.cancel()
                utt = None
                ptt_in_flight = max(0, ptt_in_flight - 1)
            ptt_in_flight += 1
            if front:
                front.hush()
                pressed = loop.call_later(0 if msg.get("click") else 0.3, front.key_down)
            pause(for_ptt=True)
            utt = Utterance(cfg, lexicon.corpus(), partial)
            utt._ptt_epoch = getattr(front, "_halt_epoch", 0) if front else stop_epoch
            heard_seq += 1
            utt._ptt_seq = heard_seq
            last_ptt_seq = utt._ptt_seq
            live_seq = None
            dispatched_live = None
            dispatched_slot = None
            if not front and listener is not None and hasattr(listener, "mark_event"):
                listener.mark_event(utt._ptt_seq)
            utt.start()
            if msg.get("click"):
                ending = asyncio.create_task(until_said(utt))
        elif kind == "ptt_up" and utt:
            u, utt = utt, None
            if front and pressed and pressed.when() > loop.time() and not pressed.cancelled():
                pressed.cancel()
                front.key_down()
            asyncio.create_task(push_to_talk_done(u, getattr(u, "_ptt_epoch", 0)))
        elif kind == "ptt_cancel" and utt:
            ptt_in_flight = max(0, ptt_in_flight - 1)
            utt.cancel()
            utt = None
            if front and pressed:
                if pressed.when() > loop.time():
                    pressed.cancel()
                else:
                    await front.key_up("")
            resume()
        elif kind == "listen":
            if msg.get("on") and no_voice:
                await hands.status("error", no_voice, [])
            elif msg.get("on"):
                await listen_on()
            elif native_audio and front is not None:
                if hasattr(front, "on_listen_off"):
                    front.on_listen_off()
                else:
                    front.listening = False
                log("always listening: off (native omni)")
            elif listener:
                unresolved_verbal = bool(
                    getattr(listener, "_verbal_interrupted", False)
                    or getattr(listener, "_verbal_partial_seen", False)
                )
                lost_cut = listener._replay_cutoff_seq() if hasattr(listener, "_replay_cutoff_seq") else None
                listen_epoch += 1
                live_seq = None
                live_replay_seq = None
                dispatched_live = None
                max_live_arr_by_orig.clear()
                live_command_seqs.clear()
                live_orig_seq.clear()
                listener.stop()
                listener = None
                if front:
                    if hasattr(front, "on_listen_off"):
                        front.on_listen_off()
                    else:
                        front.listening = False
                        front._listen_epoch = getattr(front, "_listen_epoch", 0) + 1
                elif unresolved_verbal:
                    speech_lost(lost_cut)
                resume()
                log("always listening: off")
        elif kind == "log":
            log(str(msg.get("text", ""))[:300])
        elif kind == "task":
            if front:
                front.submit(msg.get("text", ""))
            elif why := config.why_off(cfg, "tasks"):
                await hands.status("error", why, [])
            else:
                start_task(msg.get("text", ""))
        elif kind == "user_input" and front:
            front.user_input(msg.get("kind", ""))
        elif kind == "reset":
            stop_epoch += 1
            live_seq = None
            live_replay_seq = None
            dispatched_live = None
            dispatched_slot = None
            pending_commands.clear()
            pending_arrivals.clear()
            max_live_arr_by_orig.clear()
            max_live_arr_by_slot.clear()
            live_command_ends.clear()
            live_command_seqs.clear()
            live_orig_seq.clear()
            live_slot_key.clear()
            slot_last_words.clear()
            completed_slots.clear()
            if utt:
                utt.cancel()
                utt = None
                ptt_in_flight = max(0, ptt_in_flight - 1)
            if hasattr(agent, "history"):
                agent.history.clear()
            if busy():
                running.cancel()
            if front:
                asyncio.create_task(front.reset())
            elif listener:
                listener.reset_stream()
            resume()
        elif kind == "stop":
            stop_epoch += 1
            live_seq = None
            live_replay_seq = None
            dispatched_live = None
            dispatched_slot = None
            pending_commands.clear()
            pending_arrivals.clear()
            max_live_arr_by_orig.clear()
            max_live_arr_by_slot.clear()
            live_command_ends.clear()
            live_command_seqs.clear()
            live_orig_seq.clear()
            live_slot_key.clear()
            slot_last_words.clear()
            completed_slots.clear()
            if utt:
                utt.cancel()
                utt = None
                ptt_in_flight = max(0, ptt_in_flight - 1)
            if front:
                front.halt()
                asyncio.create_task(hands.status("stopped", "Stopped", front.steps))
            elif listener:
                listener.reset_stream()
            if busy():
                running.cancel()
                log("stopped by Esc")
            resume()


async def one_task(text: str) -> None:
    cfg = config.fit(config.load())
    agent = Agent(cfg, Hands(), log)
    await agent.run(text)


async def observe() -> None:
    obs = await Hands().observe()
    print(fmt_obs(obs))
    print(f"\n({len(obs.get('elements', []))} elements, read {obs.get('read_ms')} ms, visited {obs.get('visited')})")


async def hotwords() -> None:
    cfg = config.load()
    lex = Lexicon(contact_cmd=str((cfg.get("lexicon") or {}).get("contact_cmd") or ""))
    await lex.refresh_contacts(log)
    words = lex.hotwords()
    print(f"{len(words)} dynamic hotwords ({len(lex.contacts)} contacts, {len(lex.screen)} seen on screen):")
    print(", ".join(words[:200]))


async def check() -> None:
    cfg = config.fit(config.load())
    ok, off = True, cfg["off"]

    def line(good: bool, what: str, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{'OK' if good else 'FAIL'} {what}" + (f": {detail}" if detail else ""))

    used = [p for p in config.conf_files() if p.is_file()]
    line(bool(used), "Config file", ", ".join(map(str, used)) or f"missing {config.CONF_PATH}")
    line(True, "Model profile", cfg["models"])
    for f in cfg["setup"]["features"]:
        if f["state"] != "on":
            print(f"WARN {f['name']}: {'off, ' if f['state'] == 'off' else ''}{f['note']}")
    line("tasks" not in off, "Tasks", config.why_off(cfg, "tasks"))
    from .minicpm_realtime import MiniCPMTransport, is_minicpm_realtime, resolve_minicpm_cert

    native_mcpm = is_minicpm_realtime(cfg.get("realtime"))
    if native_mcpm:
        rt = cfg["realtime"]
        t0 = time.perf_counter()
        try:
            tr = MiniCPMTransport(
                url=str(rt["url"]),
                model=str(rt["model"]),
                api_key=config.secret(rt["key"]) or "",
                ca_cert=resolve_minicpm_cert(rt),
                generate_audio=False,
                fc_duplex=True,
                tools=[],
                timeout=20.0,
                busy_retries=1,
            )
            ev = await tr.open()
            await tr.close()
            line(True, f"native omni {rt['model']}", f"{(time.perf_counter() - t0) * 1000:.0f} ms (session {ev.get('session_id', '')})")
        except Exception as exc:  # noqa: BLE001
            line(False, f"native omni {rt['model']}", f"{type(exc).__name__}: {exc}"[:160])
    else:
        for role in config.ROLES:
            spec = cfg[role]
            if not spec["model"] or not config.secret(spec["key"]):
                continue
            try:
                llm = LLM(spec)
                await llm.json([{"role": "user", "content": 'Reply ONLY JSON: {"ok": true}'}], max_tokens=50)
                line(True, f"{role} {spec['model']}", f"{llm.last_ms:.0f} ms")
            except Exception as exc:  # noqa: BLE001
                line(False, f"{role} {spec['model']}", str(exc)[:160])
        rt = cfg["realtime"]
        if rt.get("enabled") and rt.get("model"):
            import websockets

            t0 = time.perf_counter()
            try:
                async with websockets.connect(
                    f"{rt['url']}?model={rt['model']}",
                    proxy=None,
                    open_timeout=10,
                    additional_headers={"Authorization": "Bearer " + (config.secret(rt["key"]) or "")},
                ) as ws:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), 10))
                line(
                    ev.get("type") == "session.created",
                    f"realtime {rt['model']}",
                    f"{(time.perf_counter() - t0) * 1000:.0f} ms" if ev.get("type") == "session.created" else str(ev)[:120],
                )
            except Exception as exc:  # noqa: BLE001
                line(False, f"realtime {rt['model']}", f"{type(exc).__name__}: {exc}"[:160])
        if "voice" not in off:
            u = Utterance(cfg, None, lambda t: None)
            u.start()
            u.feed(b"\x00\x00" * 16000)
            await u.finish()
            line(u.error is None, "Speech recognition", u.error or "connected")
    try:
        h = await Hands().call("/health")
        miss = [
            n
            for k, n in (("ax", "Accessibility"), ("screen", "Screen Recording"), ("mic", "Microphone"))
            if not h.get(k) and not (k == "mic" and "voice" in off)
        ]
        line(not miss, "Glide.app permissions", "Missing " + ", ".join(miss) if miss else "all granted")
    except Exception:  # noqa: BLE001
        line(False, "Glide.app", "not running (run make app first)")
    print(
        "Issues found (see FAIL lines above)"
        if not ok
        else "Ready (add keys for WARN features to enable everything)"
        if any(f["state"] != "on" for f in cfg["setup"]["features"])
        else "All checks passed"
    )


async def run_headless(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="glide_brain run")
    p.add_argument("--task", required=True, help="Task instruction to execute")
    p.add_argument("--config", default="", help="Path to TOML/JSON config file")
    p.add_argument("--models", default="", help="Model set override")
    p.add_argument("--backend", default="auto", choices=("auto", "mac", "linux"))
    p.add_argument("--display", default="", help="X11 display for linux backend (e.g. :99)")
    p.add_argument("--out", default="", help="Directory for result.json, telemetry.jsonl, and history")
    p.add_argument("--minutes", type=float, default=10.0, help="Max task duration in minutes")
    p.add_argument("--max-looks", type=int, default=400, help="Max strong-model looks")
    p.add_argument("--audio-feed", default="", help="Path to JSONL audio event feed")
    p.add_argument("--allow-shell", action="store_true", help="Enable System-2 desktop shell action")
    p.add_argument("--no-reflex", action="store_true", help="Disable fast reflex vision model")
    p.add_argument("--no-controller", action="store_true", help="Disable 60Hz sandboxed VisionController")
    p.add_argument("--no-verify", action="store_true", help="Skip post-done visual verification")
    p.add_argument("--continuous", action="store_true", help="Multi-round continuous session")
    args = p.parse_args(argv)

    from .minicpm_realtime import is_minicpm_realtime

    cfg = config.load_file(args.config, args.models or None) if args.config else config.load(args.models or None)
    cfg["continuous"] = bool(args.continuous)
    native_mcpm = is_minicpm_realtime(cfg.get("realtime"))
    if not native_mcpm:
        cfg["realtime"]["model"] = ""
    cfg["realtime"]["speak"] = False
    cfg["realtime"]["stream"] = False
    if not args.audio_feed:
        cfg.setdefault("off", {})["voice"] = "headless typed-only run"
    cfg["realtime"]["verify"] = not args.no_verify
    cfg["realtime"]["max_task_min"] = float(args.minutes)
    cfg["realtime"]["max_looks"] = int(args.max_looks)
    cfg["realtime"]["confirm_s"] = 0.0
    if args.no_reflex:
        cfg["reflex"]["model"] = ""
    cfg.setdefault("system2", {})
    cfg["system2"]["allow_shell"] = bool(args.allow_shell)
    if args.no_controller:
        cfg["system2"]["allow_controller"] = False

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    hands_kwargs = {}
    if args.display:
        hands_kwargs["display"] = args.display
    if out_dir and (args.backend == "linux" or (args.backend == "auto" and sys.platform.startswith("linux"))):
        hands_kwargs["shared_frames_path"] = str(out_dir / "frames.bin")

    hands = make_hands(args.backend, **hands_kwargs)
    t0 = time.perf_counter()
    front = make_front(cfg, hands, log=log, audio_feed_path=args.audio_feed or None, out_dir=out_dir)
    front.request = args.task
    front.t_stop = t0
    front.t_task = t0
    front.task_open = True
    if native_mcpm:
        log(
            f"headless run: backend={type(hands).__name__}, native_omni={cfg['realtime']['model']}, "
            f"controller={cfg['system2']['allow_controller']}, audio_feed={args.audio_feed or 'off'}"
        )
    else:
        log(
            f"headless run: backend={type(hands).__name__}, precise={cfg['precise']['model']}, "
            f"reflex={cfg['reflex']['model'] or 'off'}, system2={cfg['system2'].get('model') or 'precise'}, "
            f"shell={cfg['system2']['allow_shell']}, audio_feed={args.audio_feed or 'off'}"
        )
    finished, seen_done, error = "", False, ""
    try:
        if native_mcpm and hasattr(front, "run_headless_task"):
            finished, seen_done = await asyncio.wait_for(
                front.run_headless_task(args.task, minutes=float(args.minutes), max_looks=int(args.max_looks)),
                timeout=max(5.0, float(args.minutes) * 60.0),
            )
        else:
            obs = await front._observe_safely()
            front.obs, front.shot = obs, obs.get("screenshot")
            front.before = f"{obs.get('app') or '-'} | {obs.get('window') or '-'}"
            finished, seen_done = await asyncio.wait_for(
                front._drive(args.task, 0),
                timeout=max(5.0, float(args.minutes) * 60.0),
            )
            if seen_done and cfg["realtime"].get("verify") and not front.continuous:
                rem_s = max(5.0, float(args.minutes) * 60.0 - (time.perf_counter() - t0))
                ver_res = await asyncio.wait_for(
                    front._verify_check(args.task, list(front.steps), finished),
                    timeout=min(45.0, rem_s),
                )
                if ver_res and ver_res.get("agree") is False and ver_res.get("say"):
                    front.notes.append(f"(Verification found incomplete result: {ver_res['say']})")
                    rem_s = max(5.0, float(args.minutes) * 60.0 - (time.perf_counter() - t0))
                    finished, seen_done = await asyncio.wait_for(front._drive(args.task, 0), timeout=rem_s)
    except (TimeoutError, asyncio.TimeoutError):
        finished, error = "timeout", f"timeout after {args.minutes:.1f} min"
        log(f"headless run: {error}")
    except Exception as exc:  # noqa: BLE001
        finished, error = f"error: {exc}", f"{type(exc).__name__}: {exc}"
        log(f"headless run crashed: {error}")
    finally:
        front.stop()
        if hasattr(hands, "close"):
            try:
                hands.close()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    summary = {
        "task": args.task,
        "finished": finished,
        "seen_done": seen_done,
        "error": error,
        "elapsed_s": round(elapsed, 2),
        "looks": front.looks,
        "steps": front.steps,
        "telemetry": front.telemetry.summary(),
    }
    if out_dir:
        (out_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"headless done in {elapsed:.1f}s ({front.looks} looks, {len(front.steps)} steps): {finished}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if cmd == "serve":
        asyncio.run(serve())
    elif cmd == "task":
        asyncio.run(one_task(" ".join(sys.argv[2:])))
    elif cmd == "run":
        asyncio.run(run_headless(sys.argv[2:]))
    elif cmd == "observe":
        asyncio.run(observe())
    elif cmd == "hotwords":
        asyncio.run(hotwords())
    elif cmd == "check":
        asyncio.run(check())
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
