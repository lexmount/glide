"""glide_brain serve        run under Glide.app (JSON lines on stdin)
glide_brain task "..."   run one task against a running Glide.app
glide_brain observe      print what the planner would see now"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import sys
import time

from . import config
from .agent import Agent, fmt_obs
from .asr import Utterance
from .hands import Hands

STOP_ONLY = re.compile(r"^(停|停下|停止|别做了|算了|取消|stop)[。！!.\s]*$", re.I)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


async def serve() -> None:
    cfg = config.load()
    hands = Hands()
    agent = Agent(cfg, hands, log)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    running: asyncio.Task | None = None
    utt: Utterance | None = None
    t_release = 0.0
    log(f"brain ready: planner {cfg['planner']['model']}, vision {cfg['vision']['model']}, asr {cfg['asr']['model']}")

    def start_task(text: str) -> None:
        nonlocal running
        if running and not running.done():
            running.cancel()
        log(f"task: {text}")
        running = asyncio.create_task(agent.run(text))

    def partial(text: str) -> None:
        asyncio.create_task(hands.status("listening", text or "…"))

    while line := await reader.readline():
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "ptt_down":
            # Talking over a running task interrupts it; the next request
            # sees what was done (recent-task history).
            if running and not running.done():
                running.cancel()
                log("interrupted by push to talk")
            utt = Utterance(cfg, partial)
            utt.start()
        elif kind == "audio" and utt:
            utt.feed(base64.b64decode(msg["pcm"]))
        elif kind == "ptt_up" and utt:
            t_release = time.perf_counter()
            u, utt = utt, None
            text = await u.finish()
            log(f"heard ({(time.perf_counter() - t_release) * 1000:.0f} ms after release): {text!r} {u.error or ''}")
            if not text:
                await hands.status("error", u.error or "没听清，再说一次")
            elif STOP_ONLY.match(text):
                await hands.status("stopped", "已停止")
            else:
                start_task(text)
        elif kind == "task":
            start_task(msg.get("text", ""))
        elif kind == "stop":
            if running and not running.done():
                running.cancel()
                log("stopped by Esc")


async def one_task(text: str) -> None:
    cfg = config.load()
    agent = Agent(cfg, Hands(), log)
    await agent.run(text)


async def observe() -> None:
    obs = await Hands().observe()
    print(fmt_obs(obs))
    print(f"\n({len(obs.get('elements', []))} elements, read {obs.get('read_ms')} ms, visited {obs.get('visited')})")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if cmd == "serve":
        asyncio.run(serve())
    elif cmd == "task":
        asyncio.run(one_task(" ".join(sys.argv[2:])))
    elif cmd == "observe":
        asyncio.run(observe())
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
