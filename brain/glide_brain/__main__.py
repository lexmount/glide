"""glide_brain serve        run under Glide.app (JSON lines on stdin)
glide_brain task "..."   run one task against a running Glide.app
glide_brain run ...      run one headless task (Linux X11 or macOS) with full synthesis stack
glide_brain observe      print what the planner would see now
glide_brain hotwords     print the dynamic words speech recognition is told to expect
glide_brain check        check keys, models, speech recognition and Glide.app permissions"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from . import config
from .agent import Agent, fmt_obs
from .asr import REFUSED, Listener, Utterance, refused
from .captions import CaptionFront, front as make_front
from .hands import Hands, make_hands
from .lexicon import Lexicon
from .llm import LLM
from .realtime import UNREACHABLE, RealtimeFront, unreachable
from .text_utils import bare_alnum

END_S = 1.6
NOTHING_S = 8.0
PAUSE_TIMEOUT_S = 8
BAD_CONF = 78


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
    pressed: asyncio.TimerHandle | None = None
    ending: asyncio.Task | None = None  # noqa: F841
    asyncio.create_task(lexicon.refresh_contacts(log))
    if cfg["realtime"].get("enabled"):
        front = make_front(cfg, hands, log, lexicon, caption=lambda: caption)
        front.start()
    log(
        f"brain ready: models {cfg['models']}, planner {cfg['planner']['model']}, vision {cfg['vision']['model']}, "
        f"precise {cfg['precise']['model']}, asr {cfg['asr']['resource']}"
    )

    def busy() -> bool:
        return bool(running and not running.done())

    def resume() -> None:
        nonlocal resume_later
        if resume_later:
            resume_later.cancel()
            resume_later = None
        agent.gate.set()

    def pause() -> None:
        nonlocal resume_later, t_speech
        t_speech = time.perf_counter()
        if busy() and agent.gate.is_set():
            agent.gate.clear()
            log("paused: user is talking")
        if resume_later:
            resume_later.cancel()
        resume_later = loop.call_later(PAUSE_TIMEOUT_S, resume)

    def start_task(text: str) -> None:
        nonlocal running
        if busy():
            running.cancel()
            log("interrupted by new request")
        resume()
        lexicon.remember(text)
        log(f"task: {text}")
        running = asyncio.create_task(agent.run(text))

    def stop_task() -> None:
        if busy():
            running.cancel()
        resume()
        asyncio.create_task(hands.status("stopped", "Stopped"))

    def ignore() -> None:
        resume()
        if not busy():
            asyncio.create_task(hands.status("idle", "Listening" if listener else ""))

    def heard(text: str, how: str) -> None:
        log(f"heard ({how}, {(time.perf_counter() - t_speech) * 1000:.0f} ms after speech start): {text!r}")
        if not bare_alnum(text):
            return ignore()
        asyncio.create_task(judge(text, direct=(how == "push to talk")))

    async def judge(text: str, *, direct: bool = False) -> None:
        t = time.perf_counter()
        kind = await agent.intent(text, agent.history[-1]["task"] if busy() and agent.history else None)
        log(f"intent: {kind} ({(time.perf_counter() - t) * 1000:.0f} ms)")
        if kind == "stop":
            stop_task()
        elif kind == "chat" and not direct:
            ignore()
        else:
            start_task(text)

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

    async def push_to_talk_done(u: Utterance) -> None:
        t = time.perf_counter()
        text = await u.finish()
        log(f"push to talk: final {(time.perf_counter() - t) * 1000:.0f} ms after release {u.error or ''}")
        if front:
            log(f"heard (push to talk): {text!r}")
            going = front.set_aside is not None
            await front.key_up(text)
            if text or going:
                return
        elif text:
            return heard(text, "push to talk")
        else:
            resume()
        if not text:
            await hands.status(
                "error",
                REFUSED if refused(u.error) else UNREACHABLE if unreachable(u.error or "") else u.error or "Didn't catch that, please repeat",
            )

    def caption_final(text: str) -> None:
        nonlocal caption
        caption = text
        lexicon.remember(text)
        log(f"heard (caption): {text!r}")
        if front and (len(bare_alnum(text)) > 1 or isinstance(front, CaptionFront)):
            front.heard(text)

    def caption_partial(text: str) -> None:
        nonlocal caption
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
        if listener:
            return
        try:
            lexicon.see(await hands.observe())
        except Exception:  # noqa: BLE001
            pass
        await lexicon.refresh_contacts(log)
        if front:
            front.listening = True
            listener = Listener(
                cfg, lexicon.corpus, on_speech=lambda: None, on_partial=caption_partial,
                on_final=caption_final, log=log, on_refused=lambda: asyncio.create_task(voice_refused()),
            )
        else:
            listener = Listener(
                cfg, lexicon.corpus, on_speech=pause, on_partial=partial,
                on_final=lambda t: heard(t, "listening"), log=log,
                on_refused=lambda: asyncio.create_task(voice_refused()),
            )
        listener.start()
        t_listen = time.perf_counter()
        log(f"always listening: on ({'realtime ' + (cfg['realtime']['model'] or 'SemanticGate') if front else 'asr + planner'})")

    async def rest_when_unused() -> None:
        wait = float(cfg["realtime"].get("listen_idle_s", 120))
        while wait and front:
            await asyncio.sleep(min(5, wait / 4))
            is_busy = front.task_open or front.set_aside or front.speaking or (front.exec_task and not front.exec_task.done())
            if listener and not is_busy and time.perf_counter() - max(t_listen, front.t_served) > wait:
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
            if utt:
                utt.feed(pcm)
            elif listener:
                if not (front and front.speaking and not cfg["realtime"].get("barge_in", False)):
                    listener.feed(pcm)
                if front:
                    front.feed(pcm)
        elif kind == "ptt_down" and no_voice:
            await hands.status("error", no_voice, [])
        elif kind == "ptt_down":
            if front:
                front.hush()
                pressed = loop.call_later(0 if msg.get("click") else 0.3, front.key_down)
            pause()
            utt = Utterance(cfg, lexicon.corpus(), partial)
            utt.start()
            if msg.get("click"):
                ending = asyncio.create_task(until_said(utt))
        elif kind == "ptt_up" and utt:
            u, utt = utt, None
            if front and pressed and pressed.when() > loop.time() and not pressed.cancelled():
                pressed.cancel()
                front.key_down()
            asyncio.create_task(push_to_talk_done(u))
        elif kind == "ptt_cancel" and utt:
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
            elif listener:
                listener.stop()
                listener = None
                if front:
                    front.listening = False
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
        elif kind == "reset" and front:
            asyncio.create_task(front.reset())
        elif kind == "stop":
            if front:
                front.halt()
                asyncio.create_task(hands.status("stopped", "Stopped", front.steps))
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

    cfg = config.load_file(args.config, args.models or None) if args.config else config.load(args.models or None)
    cfg["continuous"] = bool(args.continuous)
    cfg["realtime"]["model"] = ""
    cfg["realtime"]["speak"] = False
    cfg["realtime"]["stream"] = False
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
    log(
        f"headless run: backend={type(hands).__name__}, precise={cfg['precise']['model']}, "
        f"reflex={cfg['reflex']['model'] or 'off'}, system2={cfg['system2'].get('model') or 'precise'}, "
        f"shell={cfg['system2']['allow_shell']}, audio_feed={args.audio_feed or 'off'}"
    )
    finished, seen_done, error = "", False, ""
    try:
        obs = await front._observe_safely()
        front.obs, front.shot = obs, obs.get("screenshot")
        front.before = f"{obs.get('app') or '-'} | {obs.get('window') or '-'}"
        finished, seen_done = await asyncio.wait_for(
            front._drive(args.task, 0),
            timeout=max(5.0, float(args.minutes) * 60.0),
        )
        if seen_done and cfg["realtime"].get("verify") and not front.continuous:
            rem_s = max(5.0, float(args.minutes) * 60.0 - (time.perf_counter() - t0))
            ok_ver, why_ver = await asyncio.wait_for(front._verify(args.task, finished), timeout=min(45.0, rem_s))
            if not ok_ver and why_ver:
                front.notes.append(f"(Verification found incomplete result: {why_ver})")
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
