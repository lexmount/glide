"""Glide on Doubao Seeduplex: one session that hears the user and talks back at
the same time (full duplex).

It talks, and says what is to be done through two tools; the strong vision
model does it, as in the other fronts. Peculiarities of the service (1.2.6.1),
as measured:
- It sees no pictures: whatever is about the screen is a task.
- After a call it likes to say that the thing is done, or to call once more. So
  Glide answers itself ("好，我来"), which takes the place of what it would say.
- It does not know what came of a task until its instructions say so.
- It takes what is said to other people for tasks, so a small model looks first.
- What it hears comes as the whole sentence so far each time. After `response.cancel`
  it reports the start of a sentence that nobody says: only text counts.
- Sound has to arrive in packets of 20 ms at the pace of time, neither slower nor
  faster, or not at all after `input_audio_mute.commit`.
- A session has to be closed with `session.close`, and the answer waited for."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from array import array
from collections import deque

import websockets

from . import config
from .agent import STOP_ONLY, intent
from .captions import CaptionFront, _NoSession
from .realtime import EMOJI, FILLER, RECONNECTING, UNREACHABLE, aloud, unreachable

PACKET = 640  # 20 ms of 16 kHz PCM16
QUIET = 200  # a packet with no sample above this has no speech in it
RATE_OUT = 24000

INSTRUCTIONS = """你是 Glide，住在用户的 Mac 里的语音助手，说话自然、简短，像熟悉的同事。电脑上的事由另一个能看见屏幕的程序去做，你用 do 交给它，做完由它告诉用户。
- 用户要在电脑上做事（打开、点击、输入、查找、发送、画、写、改刚才做的东西），或者问的事非看屏幕、看文件不可（“这个报错是什么意思”“上面写了什么”）、是最新的消息（天气、新闻、价格）：调用一次 do，把要求写进 task，照用户原话，不加自己的猜测。不要说你看不见屏幕。
- 同一个要求只调用一次。用户又提出新的要求、补充或纠正（“不对，改成…”“再加上…”）时才再调用。
- 用户要你停下：调用 stop。“关掉某个东西”是让你去关，不是让你停。
- 用户问知识（历史、科学、怎么做某事、“讲讲…”）、要建议、聊天：直接用一两句话回答，不调用工具。
- 对话里已经说过结果的事，用户再问就照那个结果直接回答，不再调用工具。
- 工具返回“进行中”就是还没有做完：绝不说已经做好了，也不要编结果；用户问进度，就说还在做。
- 用户只是应一声（嗯、好的），或者话不是对你说的（叫着别人、打电话、和旁边的人聊、自言自语）：不要回答，也不调用工具。
- 回答里不要有表情符号、列表或网址。"""

GOING = json.dumps({"status": "进行中，还没有做完", "note": "不要说话，做完会由另一个程序告诉用户"}, ensure_ascii=False)
NOT_MEANT = json.dumps({"status": "没有做：这不是要在电脑上做的事", "note": "如果用户是在问你，直接用一两句话回答；如果是在和别人说话，什么都不要说"},
                       ensure_ascii=False)
# What Glide says when it sets to work, in turn.
YES = ("好，我来。", "好的，这就去。", "行，稍等。")


def _tool(name: str, what: str, props: dict, req: list[str]) -> dict:
    return {"type": "function", "name": name, "description": what, "parameters": {"type": "object", "properties": props, "required": req}}


TOOLS = [_tool("do", "在用户的电脑上做一件事，或者改正、补充正在做的事", {"task": {"type": "string", "description": "用户的要求，照原话写完整"}}, ["task"]),
         _tool("stop", "停下正在做的事", {}, [])]


class Refused(Exception):
    """The service will not serve us: trying again is no use."""


class DuplexFront(CaptionFront):
    KEEP_S = 45.0  # the session stays this long after it was last needed: it is billed by the minute
    ANSWER_S = 7.0  # no reply and no call after a sentence: nothing was wanted

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.line_ws = None  # the session (`ws` only says that typed tasks may start)
        self.needed = asyncio.Event()
        self.holding = False  # push to talk
        self.t_needed = 0.0
        self.packets: deque[bytes | str] = deque(maxlen=500)  # sound (at most 10 s) and events, in order
        self.part = b""
        self.fresh = asyncio.Event()
        self.in_turn = False  # the user is saying something
        self.t_turn = 0.0
        self.over_own_voice = False  # it began while Glide was talking
        self.heard_so_far = ""
        self.sentence = ""  # as it was understood in the end
        self.called = False  # this turn led to a call
        self.replying = False
        self.reply = ""
        self.spoken = ""  # the last one, also when a new turn has begun
        self.settle: asyncio.TimerHandle | None = None
        self.sounds: asyncio.Queue = asyncio.Queue()  # what the app is to play, in order
        self.echo_gone = False
        self.sound_until = 0.0
        self.own: asyncio.Task | None = None  # saying something by itself
        self.yes = 0
        self.judging: tuple[str, asyncio.Task] | None = None  # a sentence, and whether it was meant for Glide

    # -- the microphone ---------------------------------------------------

    def listen(self, on: bool) -> None:
        self.listening = on
        self._mic(on or self.holding)

    def hold(self, down: bool, cancelled: bool = False) -> None:
        self.holding = down
        if down:
            self.hush()
        elif not self.listening:
            if cancelled:
                self.packets.clear()
            else:
                self._after_sound("input_audio_buffer.commit")
        self._mic(down or self.listening)
        if cancelled and not self.listening:
            self.t_needed = float("-inf")

    def _mic(self, on: bool) -> None:
        self.t_needed = time.perf_counter()
        if on:
            self.needed.set()
        self._after_sound("input_audio_unmute.commit" if on else "input_audio_mute.commit")

    def _after_sound(self, kind: str) -> None:
        """An event about the sound: sent when all the sound before it has been."""
        self.packets.append(kind)
        self.fresh.set()

    def _wanted(self) -> bool:
        """There is something to hear, or something heard that was not sent yet.
        What was said long ago is not acted on any more."""
        return self.listening or self.holding or (
            any(isinstance(p, bytes) for p in self.packets) and time.perf_counter() - self.t_needed < 10)

    def feed(self, pcm16k: bytes) -> None:
        if self.closed or not (self.listening or self.holding):
            return
        self.t_needed = time.perf_counter()
        self.needed.set()
        data = self.part + pcm16k
        n = len(data) // PACKET * PACKET
        self.part = data[n:]
        for i in range(0, n, PACKET):
            self.packets.append(data[i:i + PACKET])
        self.fresh.set()

    def _deaf(self) -> bool:
        """Glide would hear itself: no echo cancellation, and it is talking."""
        return not self.echo_gone and not self.rt.get("barge_in", False) and time.perf_counter() < self.sound_until + 0.3

    async def _pace(self, ws) -> None:
        due, muted = 0.0, False
        while ws is self.line_ws:
            if not self.packets:
                self.fresh.clear()
                await self.fresh.wait()
                continue
            p = self.packets.popleft()
            if isinstance(p, str):
                mute = p == "input_audio_mute.commit"
                if p == "input_audio_buffer.commit" or mute != muted:
                    muted = mute
                    await self._put(ws, {"type": p})
                continue
            # What was said while connecting comes late. Sending it faster is an
            # error, so the pauses are left out until it has caught up.
            if len(self.packets) > 10 and max(map(abs, array("h", p))) < QUIET:
                continue
            now = time.perf_counter()
            due = max(due + 0.02, now - 0.02)
            if due > now:
                await asyncio.sleep(due - now)
            if self._deaf():
                p = bytes(PACKET)
            await self._put(ws, {"type": "input_audio_buffer.append", "audio": base64.b64encode(p).decode()})

    # -- the session ------------------------------------------------------

    def _send(self, kind: str, **f) -> None:
        if self.line_ws is not None:
            asyncio.create_task(self._put(self.line_ws, {"type": kind, **f}))

    async def _put(self, ws, ev: dict) -> None:
        try:
            await ws.send(json.dumps(ev, ensure_ascii=False))
        except websockets.ConnectionClosed:
            pass

    async def _bye(self, ws) -> None:
        """Closed as the service wants it: it confirms, then the line goes down."""
        try:
            async with asyncio.timeout(2):
                await ws.send('{"type": "session.close"}')
                while json.loads(await ws.recv()).get("type") != "session.closed":
                    pass
        except (websockets.ConnectionClosed, TimeoutError):
            pass
        finally:
            await ws.close()

    async def _open(self, talk: bool = True):
        """A session, ready to use. `talk`: false for one that only says a text."""
        asr = self.cfg["asr"]
        ws = await websockets.connect(self.rt["url"], proxy=None, open_timeout=10, max_size=None, additional_headers={
            "X-Api-App-ID": config.secret(asr["app_id_key"]) or "", "X-Api-Access-Key": config.secret(asr["token_key"]) or "",
            "X-Api-Resource-Id": self.rt["resource"], "X-Api-App-Key": self.rt["app_key"], "X-Api-Connect-Id": str(uuid.uuid4())})
        extra: dict = {}
        if talk and self.lexicon and (words := self.lexicon.corpus()):
            extra["asr"] = {"extra": words}
        await ws.send(json.dumps({"type": "session.create", "session": self._about(talk), "extension": extra}, ensure_ascii=False))
        while True:
            e = json.loads(await asyncio.wait_for(ws.recv(), 10))
            if e.get("type") == "session.created":
                return ws
            if e.get("type") in ("error", "session.closed"):
                await ws.close()
                raise RuntimeError("no session: " + json.dumps(e.get("error") or e, ensure_ascii=False)[:200])

    def _about(self, talk: bool = True) -> dict:
        return {"model": self.rt["model"], "instructions": self._instructions() if talk else "", "tools": TOOLS if talk else [],
                "audio": {"input": {"format": {"type": "pcm", "rate": 16000}},
                          "output": {"format": {"type": "pcm_s16le", "rate": RATE_OUT}, "voice": self.rt["voice"]}}}

    def _instructions(self) -> str:
        past = "".join(f"\n- {p['request'][-200:]} → {p['result'][:200]}" for p in self.past[-4:])
        return (INSTRUCTIONS + f"\n现在是 {time.strftime('%Y-%m-%d %H:%M')}，星期{'一二三四五六日'[time.localtime().tm_wday]}。"
                + (f"\n之前做过的事：{past}" if past else ""))

    async def _run(self) -> None:
        self.ws, self.t_connected = _NoSession(), float("inf")  # typed tasks need no session
        self.log(f"realtime: connected (Doubao realtime {self.rt['model']} when you talk, then {self.precise.spec['model']})")
        helpers = [asyncio.create_task(x) for x in (self._reach(), self._drain(), self._player())]
        await self._load_apps()
        try:
            while not self.closed:
                await self.needed.wait()
                if not self._wanted():
                    self.needed.clear()
                    self.packets.clear()
                    self.line.say("session", "")
                    continue
                t = time.perf_counter()
                try:
                    await self._session()
                    if time.perf_counter() - t < 5 and self._wanted():
                        await asyncio.sleep(2)  # closed at once: do not open one after the other
                except asyncio.CancelledError:
                    raise
                except Refused as exc:
                    await self._refused(str(exc))
                except Exception as exc:  # noqa: BLE001 - connect again after a dropped session
                    self.log(f"realtime: {type(exc).__name__}: {str(exc)[:200]}")
                    self.no_line += 1
                    self.line.say("session", RECONNECTING if self.listening or self.holding else "")
                    if self.no_line == 3 and unreachable(exc):
                        await self.hands.status("error", UNREACHABLE, self.steps)
                    await asyncio.sleep(min(5, self.no_line))
        finally:
            for h in helpers:
                h.cancel()

    async def _drain(self) -> None:
        while True:
            await self.outbox.get()  # written for the other realtime model

    async def _session(self) -> None:
        t = time.perf_counter()
        try:
            ws = await self._open()
        except websockets.InvalidStatus as exc:
            body = (exc.response.body or b"").decode(errors="replace")
            if exc.response.status_code in (401, 403, 429):
                raise Refused(f"HTTP {exc.response.status_code} {body[:200]}") from None
            raise
        self.log(f"realtime: talking to Doubao ({(time.perf_counter() - t) * 1000:.0f} ms)")
        self.no_line, self.line_ws, self.replying = 0, ws, False
        self.line.say("session", "")
        self.fresh.set()
        jobs = [asyncio.create_task(self._pace(ws)), asyncio.create_task(self._until_idle(ws))]
        try:
            async for raw in ws:
                e = json.loads(raw)
                if e.get("type") == "session.closed":
                    return
                await self._on_duplex(e)
        finally:
            self.line_ws = None
            for j in jobs:
                j.cancel()
            await ws.close()

    async def _until_idle(self, ws) -> None:
        while True:
            await asyncio.sleep(1)
            quiet = time.perf_counter() - self.t_needed > self.KEEP_S
            if quiet and not self.listening and not self.holding and not self.replying:
                self.needed.clear()
                self.line_ws = None  # what is said from now on is for the next one
                self.log("realtime: not needed for a while, session closed")
                await self._put(ws, {"type": "session.close"})
                await asyncio.sleep(2)
                await ws.close()  # it did not confirm
                return

    async def _refused(self, why: str) -> None:
        self.log(f"realtime: Doubao realtime refused: {why}")
        self.listening = self.holding = False
        self.needed.clear()
        self.packets.clear()
        busy = "429" in why or "concurren" in why.lower()
        try:
            await self.hands.call("/listen", {"on": False})
        except Exception:  # noqa: BLE001 - Glide.app restarting
            pass
        await self.hands.status("error", "同时使用的人太多，稍后再试。可以照常打字" if busy
                                else "豆包实时语音用不了：这个应用没有开通，或者额度用完了。可以换个模型组合，或照常打字", [])

    # -- what comes back --------------------------------------------------

    async def _on_duplex(self, e: dict) -> None:
        kind = e.get("type", "")
        if kind.startswith("conversation.item.input_audio_transcription."):
            self.t_needed = time.perf_counter()
            if kind.endswith(".delta") and e.get("delta"):
                self._hears(e["delta"])
            elif kind.endswith(".completed"):
                self._sentence(str(e.get("transcript") or e.get("text") or self.heard_so_far).strip())
            elif kind.endswith(".failed"):
                self._sentence("")
        elif kind == "response.created":
            self.replying, self.reply = True, ""
        elif kind == "response.output_text.delta":
            self.reply += e.get("delta") or ""
        elif kind == "response.output_text.done":
            self.reply = self.spoken = EMOJI.sub("", str(e.get("text") or self.reply)).strip()
            self._conclude_in(0.6)  # a call may still follow
        elif kind == "response.output_audio.delta":
            self.sounds.put_nowait(e.get("delta") or "")
        elif kind == "response.canceled":  # the user talks over it
            self.replying, self.reply = False, ""
            self._silence()
        elif kind == "response.done":
            self.replying = False
            self.t_needed = time.perf_counter()
            n = ((e.get("response") or {}).get("usage") or {}).get("total_tokens")
            self.log(f"realtime: reply done, {n} tokens")
        elif kind == "response.function_call_arguments.done":
            await self._calls(e.get("items") or [])
        elif kind == "error":
            self.log("realtime error: " + json.dumps(e.get("error") or e, ensure_ascii=False)[:300])

    def _new_turn(self) -> None:
        self.in_turn, self.t_turn = True, time.perf_counter()
        self.over_own_voice = self.t_turn < self.sound_until + 1
        self.heard_so_far = self.sentence = self.reply = ""
        self.called = False
        self._cancel_settle()

    def _hears(self, so_far: str) -> None:
        if not self.in_turn:
            self._new_turn()
        self.heard_so_far = so_far
        if self.called:
            return  # it knew enough, and is at it already
        self._begin()  # silent, and a running task waits until we know what they want
        asyncio.create_task(self.hands.status("listening", self.heard_so_far))
        if STOP_ONLY.match(self.heard_so_far.strip()):
            self.hush()

    def _sentence(self, text: str) -> None:
        if not self.in_turn:
            self._new_turn()
        self.in_turn, self.heard_so_far, self.sentence = False, "", text
        if self.lexicon and text:
            self.lexicon.remember(text)
        self.log(f"heard: {text!r}")
        bare = re.sub(r"\W", "", text)
        if self.called and not STOP_ONLY.match(text):
            return  # what it called for is being done: nothing to pause
        self._begin()
        self._end()
        own = len(bare) > 1 and self.over_own_voice and bare in re.sub(r"\W", "", self.last_said + self.spoken)
        if own:
            self.log("realtime: that is Glide's own voice, ignored")
        if STOP_ONLY.match(text) and not own:
            self._stop_all()
        elif not bare or own or FILLER.match(bare):
            self.exec_task = asyncio.create_task(self._not_for_us())
        else:
            self.said = text
            self.t_stop = time.perf_counter()
            self._judge_it(text)  # already now: a call may follow
            if self.reply:
                self._conclude_in(0.6)  # it answered before the text was final
            else:
                self._conclude_in(self.ANSWER_S)

    def _never_ended(self) -> None:
        self.in_turn, self.heard_so_far = False, ""
        super()._never_ended()

    def halt(self) -> None:
        self._cancel_settle()
        self._end()
        super().halt()

    async def _submit_text(self, text: str, t: float) -> None:
        self._cancel_settle()  # typed: what was said before no longer counts
        self._end()
        await super()._submit_text(text, t)

    def _stop_all(self) -> None:
        self.called = True
        self._send("response.cancel")
        self.halt()
        asyncio.create_task(self.hands.status("stopped", "已停止", self.steps))

    def _cancel_settle(self) -> None:
        if self.settle:
            self.settle.cancel()
            self.settle = None

    def _conclude_in(self, s: float) -> None:
        self._cancel_settle()
        self.settle = asyncio.get_running_loop().call_later(s, self._conclude)

    def _conclude(self) -> None:
        """The sentence led to no call: it was answered in words, or not meant for Glide."""
        self.settle = None
        if self.called or self.talking:
            return
        reply = self.reply
        if reply:
            self.log(f"realtime: said {reply[:120]!r}")

        async def go() -> None:
            waiting = bool(self.set_aside)
            if reply:
                self.past = (self.past + [{"request": self.said, "steps": [], "result": reply}])[-6:]
                await self.hands.status("done", reply, [])
            if waiting:
                await self._not_for_us()
            elif not reply:
                await self.hands.status("idle", "常听中" if self.listening else "")
        self.exec_task = asyncio.create_task(go())

    async def _calls(self, items: list[dict]) -> None:
        self._cancel_settle()
        self._end()
        again, self.called = self.called, True
        out, todo = [], ""
        stopped = self.t_halt > self.t_turn  # the user pressed or said stop after this
        for c in items:
            try:
                args = json.loads(c.get("arguments") or "{}")
            except ValueError:
                args = {}
            self.log(f"realtime: {c.get('name')} {json.dumps(args, ensure_ascii=False)[:200]}")
            if stopped:
                say = "用户已经让你停下，没有做。"
            elif c.get("name") == "do" and again and (self.task_open or self.respond_task and not self.respond_task.done()):
                say = GOING  # the same once more, in other words
            elif c.get("name") == "do" and str(args.get("task") or "").strip():
                todo = (todo + "；" if todo else "") + str(args["task"]).strip()
                say = GOING
            elif c.get("name") == "stop":
                say = "已经停下了。"
            else:
                say = "没有这个工具，或者没写要做什么。"
            out.append({"call_id": c.get("call_id"), "role": "tool", "content": [{"type": "input_text", "text": say}]})
        if todo:
            self.respond_task = asyncio.create_task(self._if_meant(todo, out))
            return
        self._send("conversation.item.create", items=out)
        if not stopped and any(c.get("name") == "stop" for c in items):
            self.halt()
            await self.hands.status("stopped", "已停止", self.steps)

    def _judge_it(self, said: str) -> asyncio.Task:
        if self.judging and self.judging[0] == said and not self.judging[1].cancelled():
            return self.judging[1]
        doing = (self.set_aside or {}).get("request") if self.set_aside else self.request if self.task_open else None
        past = "\n".join(f"- 用户：{p['request']} → {p['result']}" for p in self.past[-3:])
        self.judging = said, asyncio.create_task(intent(self.checker, said, doing, past, self.log))
        return self.judging[1]

    async def _if_meant(self, task: str, out: list[dict]) -> None:
        """Do it, unless it was said to somebody else."""
        said = self.sentence or self.heard_so_far or task
        kind = await asyncio.shield(self._judge_it(said))
        self.judging = None
        self.log(f"realtime: {said!r} is a {kind} ({self.checker.last_ms:.0f} ms)")
        if kind == "chat":
            for o in out:
                o["content"][0]["text"] = NOT_MEANT
            self._send("conversation.item.create", items=out)
            self.exec_task = asyncio.create_task(self._not_for_us())
            return
        if self.rt.get("speak", True):
            self._send("speech_text_buffer.commit", text=YES[self.yes % len(YES)])
            self.yes += 1
        self._send("conversation.item.create", items=out)
        self._start(task)

    def _start(self, task: str) -> None:
        """A new task, or a change to the one the user cut into."""
        cut = (self.set_aside or {}).get("request") if self.set_aside else self.request if self.task_open else None
        said = self.sentence or task  # (it may call before the sentence is final)
        for t in (self.exec_task, self.respond_task):
            if t and not t.done() and t is not asyncio.current_task():
                t.cancel()
        self.set_aside = None
        self.turn += 1
        self._new_task(self._cut_into(cut, said) if cut else said)
        self.exec_task = asyncio.create_task(self._take_over(task))

    def _new_task(self, request: str) -> None:
        self.request, self.by_voice, self.task_open = request, True, True
        self.t_task = self.t_active = time.perf_counter()
        self.before = f"{self.obs.get('app') or '-'}，窗口：{self.obs.get('window') or '-'}"
        self.steps, self.notes, self.t_first_action = [], [], 0.0
        self.did_risky, self.resumes, self.gain, self.looks, self.memo, self.think, self.going = False, 0, [1.0, 1.0], 0, "", False, None
        self.unmet, self.doubted = {}, False
        self.work_pid, self.last_point, self.held, self.parting = int(self.obs.get("pid") or 0), None, None, None

    async def _go_on(self) -> None:
        self.exec_task = asyncio.create_task(self._take_over(self.request))

    async def _finish(self, finished: str, seen_done: bool = False) -> None:
        await super()._finish(finished, seen_done)
        if self.line_ws is not None:
            self._send("session.update", session=self._about())

    # -- its voice --------------------------------------------------------

    async def _player(self) -> None:
        while True:
            s = await self.sounds.get()
            try:
                if s is None:
                    await self.hands.call("/quiet")
                    continue
                r = await self.hands.call("/play", {"pcm": s})
                self.echo_gone = bool(r.get("echo_gone"))
                self.sound_until = max(time.perf_counter(), self.sound_until) + len(s) * 3 / 4 / 2 / RATE_OUT
            except Exception as exc:  # noqa: BLE001 - Glide.app restarting
                self.log(f"realtime: cannot play: {type(exc).__name__}")

    def _silence(self) -> None:
        while not self.sounds.empty():
            self.sounds.get_nowait()
        self.sounds.put_nowait(None)
        self.sound_until = 0.0

    def hush(self) -> None:
        super().hush()
        if self.own and not self.own.done() and self.own is not asyncio.current_task():
            self.own.cancel()
        self._silence()

    async def speak(self, text: str) -> None:
        if not self.rt.get("speak", True) or not text.strip() or self.talking:
            return
        self.own = asyncio.current_task()
        text = aloud(EMOJI.sub("", text))
        self.last_said = text
        if self.line_ws is not None:
            self.t_needed = time.perf_counter()
            await self._put(self.line_ws, {"type": "speech_text_buffer.commit", "text": text})
            return
        try:
            await asyncio.wait_for(self._say(text), 25)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the text is in the bar
            self.log(f"realtime: could not say it: {type(exc).__name__}: {str(exc)[:120]}")

    async def _say(self, text: str) -> None:
        ws = await self._open(talk=False)
        try:
            await ws.send(json.dumps({"type": "input_audio_mute.commit"}))
            await ws.send(json.dumps({"type": "speech_text_buffer.commit", "text": text}, ensure_ascii=False))
            async for raw in ws:
                e = json.loads(raw)
                if e.get("type") == "response.output_audio.delta":
                    self.sounds.put_nowait(e.get("delta") or "")
                elif e.get("type") in ("response.output_audio.done", "response.done", "error", "session.closed"):
                    if e["type"] == "error":
                        self.log("realtime: could not say it: " + json.dumps(e.get("error"), ensure_ascii=False)[:160])
                    break
        finally:
            await self._bye(ws)
