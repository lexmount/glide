"""glide_brain serve        run under Glide.app (JSON lines on stdin)
glide_brain task "..."   run one task against a running Glide.app
glide_brain run ...      run one headless task (Linux X11 or macOS) with full synthesis stack
glide_brain observe      print what the planner would see now
glide_brain hotwords     print the words speech recognition is told to expect
glide_brain check        check keys, models, speech recognition and Glide.app permissions"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import sys
import threading
import time
from pathlib import Path

from . import config
from .agent import STOP_ONLY, Agent, fmt_obs
from .asr import REFUSED, Listener, Utterance, refused
from .hands import Hands, make_hands
from .lexicon import Lexicon
from .captions import CaptionFront, front as make_front
from .realtime import UNREACHABLE, RealtimeFront, unreachable
from .llm import LLM

END_S = 2.0  # so long without a new word, and the sentence begun with the button is over
NOTHING_S = 8.0  # the same, when nothing was said at all
# Noises and backchannel that should not interrupt anything.
FILLER = re.compile(r"^(嗯+|啊+|哦+|噢+|呃+|额+|唉+|哎+|嘿+|哈+|好的?|对|是|ok)$", re.I)
PAUSE_TIMEOUT_S = 8
BAD_CONF = 78  # exit status: starting again is no use before the conf file is put right


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


async def serve() -> None:
    hands = Hands()
    try:
        cfg = config.fit(config.load())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:  # a slip in a conf file
        why = f"配置文件有错：{exc if isinstance(exc, ValueError) else f'{type(exc).__name__} {exc}'}"
        log(why)
        await hands.setup({"error": why, "conf": str(config.CONF_PATH), "managed": config.CONF_PATH not in config.conf_files()})
        sys.exit(BAD_CONF)
    await hands.setup(cfg["setup"])
    no_voice = config.why_off(cfg, "voice")
    for what, keys in cfg["off"].items():
        log(f"{what}: off, no {', '.join(keys)}")
    lexicon = Lexicon()
    agent = Agent(cfg, hands, log, lexicon)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=2 ** 20)
    if config.WINDOWS:  # its event loop cannot wait for the pipe a parent process gives us
        def pump() -> None:
            for line in sys.stdin.buffer:
                loop.call_soon_threadsafe(reader.feed_data, line)
            loop.call_soon_threadsafe(reader.feed_eof)
        threading.Thread(target=pump, daemon=True).start()
    else:
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    running: asyncio.Task | None = None
    utt: Utterance | None = None
    listener: Listener | None = None
    front: RealtimeFront | None = None
    caption = ""
    resume_later: asyncio.Handle | None = None
    t_speech = 0.0
    t_listen = 0.0  # when always listening was switched on
    pressed: asyncio.TimerHandle | None = None  # push to talk
    ending: asyncio.Task | None = None  # noqa: F841 - kept, or it may be collected
    asyncio.create_task(lexicon.refresh_feishu(log))
    if cfg["realtime"].get("enabled"):
        # One realtime session for typed, push-to-talk and always-listening requests,
        # so every request sees the same conversation ("撤回刚才那条").
        front = make_front(cfg, hands, log, lexicon, caption=lambda: caption)
        front.start()
    log(f"brain ready: models {cfg['models']}, planner {cfg['planner']['model']}, vision {cfg['vision']['model']}, "
        f"precise {cfg['precise']['model']}, asr {cfg['asr']['resource']}")

    def busy() -> bool:
        return bool(running and not running.done())

    def resume() -> None:
        nonlocal resume_later
        if resume_later:
            resume_later.cancel()
            resume_later = None
        agent.gate.set()

    def pause() -> None:
        # Hold the next action until the sentence is finished; a cough or a
        # word that never becomes a sentence lets the task go on.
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
        asyncio.create_task(hands.status("stopped", "已停止"))

    def ignore() -> None:
        resume()
        if not busy():
            asyncio.create_task(hands.status("idle", "常听中" if listener else ""))

    def heard(text: str, how: str) -> None:
        bare = re.sub(r"[\s。，,.!！?？、~～]+", "", text)
        log(f"heard ({how}, {(time.perf_counter() - t_speech) * 1000:.0f} ms after speech start): {text!r}")
        if not bare or FILLER.match(bare):
            return ignore()
        if STOP_ONLY.match(text):
            return stop_task()
        if how == "push to talk":
            return start_task(text)
        asyncio.create_task(judge(text))

    async def judge(text: str) -> None:
        # Always listening also hears conversations with other people: only
        # what is meant for Glide may interrupt or start anything.
        t = time.perf_counter()
        kind = await agent.intent(text, agent.history[-1]["task"] if busy() and agent.history else None)
        log(f"intent: {kind} ({(time.perf_counter() - t) * 1000:.0f} ms)")
        if kind == "chat":
            ignore()
        elif kind == "stop":
            stop_task()
        else:
            start_task(text)

    def partial(text: str) -> None:
        asyncio.create_task(hands.status("listening", text or "…"))

    async def until_said(u: Utterance) -> None:
        """Begun with the button, not a key to let go of: it is over when no more
        words come. Words, not loudness: a noisy room would never be quiet."""
        said, since = "", time.perf_counter()
        while u is utt:
            await asyncio.sleep(0.1)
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
            await hands.status("error", REFUSED if refused(u.error) else UNREACHABLE if unreachable(u.error or "") else u.error or "没听清，再说一次")

    def caption_final(text: str) -> None:
        # Realtime mode: speech recognition only shows what was heard; the
        # realtime model hears the audio itself and decides.
        nonlocal caption
        caption = text
        lexicon.remember(text)
        log(f"heard (caption): {text!r}")
        if front and (len(re.sub(r"[\s。，,.!！?？、~～]+", "", text)) > 1 or isinstance(front, CaptionFront)):
            front.heard(text)

    def caption_partial(text: str) -> None:
        nonlocal caption
        caption = text
        asyncio.create_task(hands.status("listening", text or "…"))
        if front:
            front.partial(text)

    async def voice_refused() -> None:
        # The app turns the microphone off and tells us so, as when the user does it.
        try:
            await hands.call("/listen", {"on": False})
        except Exception:  # noqa: BLE001 - Glide.app restarting
            pass
        await hands.status("error", REFUSED, [])

    async def listen_on() -> None:
        nonlocal listener, front, t_listen
        if listener:
            return
        try:
            lexicon.see(await hands.observe())
        except Exception:  # noqa: BLE001 - context is a bonus
            pass
        await lexicon.refresh_feishu(log)
        if front:
            front.listening = True
            listener = Listener(cfg, lexicon.corpus, on_speech=lambda: None, on_partial=caption_partial,
                                on_final=caption_final, log=log, on_refused=lambda: asyncio.create_task(voice_refused()))
        else:
            listener = Listener(cfg, lexicon.corpus, on_speech=pause, on_partial=partial,
                                on_final=lambda t: heard(t, "listening"), log=log,
                                on_refused=lambda: asyncio.create_task(voice_refused()))
        listener.start()
        t_listen = time.perf_counter()
        log(f"always listening: on ({'realtime ' + (cfg['realtime']['model'] or 'captions') if front else 'asr + planner'})")

    async def rest_when_unused() -> None:
        """Always listening hears everybody in the room, and is billed by the
        minute: it ends by itself when nobody has asked Glide for anything for a while."""
        wait = float(cfg["realtime"].get("listen_idle_s", 120))
        while wait and front:
            await asyncio.sleep(min(5, wait / 4))
            busy = front.task_open or front.set_aside or front.speaking or front.exec_task and not front.exec_task.done()
            if listener and not busy and time.perf_counter() - max(t_listen, front.t_served) > wait:
                log(f"always listening: nothing asked for {wait:.0f} s, pausing")
                try:
                    await hands.call("/listen", {"on": False})
                    await hands.status("idle", "")
                    await hands.note("")
                except Exception:  # noqa: BLE001 - Glide.app restarting
                    pass

    resting = asyncio.create_task(rest_when_unused())  # noqa: F841 - kept, or it may be collected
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
                pressed = loop.call_later(0 if msg.get("click") else 0.3, front.key_down)  # (sooner it may be half of a double tap)
            pause()
            utt = Utterance(cfg, lexicon.corpus(), partial)
            utt.start()
            if msg.get("click"):
                ending = asyncio.create_task(until_said(utt))
        elif kind == "ptt_up" and utt:
            u, utt = utt, None
            if front and pressed.when() > loop.time() and not pressed.cancelled():
                pressed.cancel()
                front.key_down()
            asyncio.create_task(push_to_talk_done(u))
        elif kind == "ptt_cancel" and utt:  # a tap, not a hold (first half of a double tap)
            utt.cancel()
            utt = None
            if front:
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
                asyncio.create_task(hands.status("stopped", front.halt(), front.steps))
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
    lex = Lexicon()
    await lex.refresh_feishu(log)
    words = lex.hotwords()
    print(f"{len(words)} hotwords ({len(lex.feishu)} from Feishu, {len(lex.screen)} seen on screen):")
    print("、".join(words[:200]))


async def check() -> None:
    cfg = config.fit(config.load())
    ok, off = True, cfg["off"]

    def line(good: bool, what: str, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"{'✓' if good else '✗'} {what}" + (f"：{detail}" if detail else ""))

    used = [p for p in config.conf_files() if p.is_file()]
    line(bool(used), "配置文件", "、".join(map(str, used)) or f"没有 {config.CONF_PATH}")
    line(True, "模型组合", cfg["models"])
    for f in cfg["setup"]["features"]:  # a missing key is no fault, but nothing works without the first one
        if f["state"] != "on":
            print(f"○ {f['name']}：{'关，' if f['state'] == 'off' else ''}{f['note']}")
    line("tasks" not in off, "做任务", config.why_off(cfg, "tasks"))
    for role in config.ROLES:
        spec = cfg[role]
        if not spec["model"] or not config.secret(spec["key"]):
            continue
        try:
            llm = LLM(spec)
            await llm.json([{"role": "user", "content": '只回复 JSON：{"ok": true}'}], max_tokens=50)
            line(True, f"{role} {spec['model']}", f"{llm.last_ms:.0f} ms")
        except Exception as exc:  # noqa: BLE001
            line(False, f"{role} {spec['model']}", str(exc)[:160])
    rt = cfg["realtime"]
    if rt.get("enabled") and rt.get("model"):
        import websockets
        t0 = time.perf_counter()
        try:
            async with websockets.connect(f"{rt['url']}?model={rt['model']}", proxy=None, open_timeout=10, ssl=config.tls(rt['url']),
                                          additional_headers={"Authorization": "Bearer " + (config.secret(rt["key"]) or "")}) as ws:
                ev = json.loads(await asyncio.wait_for(ws.recv(), 10))
            line(ev.get("type") == "session.created", f"realtime {rt['model']}",
                 f"{(time.perf_counter() - t0) * 1000:.0f} ms" if ev.get("type") == "session.created" else str(ev)[:120])
        except Exception as exc:  # noqa: BLE001
            line(False, f"realtime {rt['model']}", f"{type(exc).__name__}: {exc}"[:160])
    if "voice" not in off:
        u = Utterance(cfg, None, lambda t: None)
        u.start()
        u.feed(b"\x00\x00" * 16000)
        await u.finish()
        line(u.error is None, "豆包语音识别", u.error or "连接正常")
    try:
        h = await Hands().call("/health")
        miss = [n for k, n in (("ax", "辅助功能"), ("screen", "屏幕录制"), ("mic", "麦克风"))
                if not h.get(k) and not (k == "mic" and "voice" in off)]
        line(not miss, "Glide.app 权限", "缺少 " + "、".join(miss) if miss else "需要的都已开启")
    except Exception:  # noqa: BLE001
        line(False, "Glide.app", "没有在运行（先 make app）")
    print("有问题，见上面的 ✗" if not ok else "正常，标 ○ 的功能补上 key 才会完整" if any(f["state"] != "on" for f in cfg["setup"]["features"]) else "全部正常")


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
    p.add_argument("--audio-feed", default="", help="Path to JSONL audio event feed (e.g. /run/audio/events.jsonl)")
    p.add_argument("--allow-shell", action="store_true", help="Enable System-2 desktop shell action (OSWorld/local)")
    p.add_argument("--no-reflex", action="store_true", help="Disable fast reflex vision model")
    p.add_argument("--no-controller", action="store_true", help="Disable 60Hz sandboxed VisionController")
    p.add_argument("--no-verify", action="store_true", help="Skip post-done visual verification")
    p.add_argument("--continuous", action="store_true", help="Multi-round continuous session (spoken stop halts current action without exiting)")
    args = p.parse_args(argv)

    cfg = config.load_file(args.config, args.models or None) if args.config else config.load(args.models or None)
    cfg["continuous"] = bool(args.continuous)
    cfg["realtime"]["model"] = ""  # Headless text-driven mode uses CaptionFront + Precise/Reflex/Controller directly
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
    front = make_front(
        cfg,
        hands,
        log=log,
        audio_feed_path=args.audio_feed or None,
        out_dir=out_dir,
    )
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
