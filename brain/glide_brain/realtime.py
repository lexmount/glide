"""Always-listening mode on a realtime model (gpt-realtime over WebSocket).

The microphone streams straight into one realtime session. The server finds
where you start and stop talking. When you start, whatever Glide is doing
stops before its next action and a fresh observation (screenshot + element
list) goes into the conversation; when you stop, the model answers with tool
calls. Glide runs them, sends back the results and a new observation, and
asks again until the model calls `done`. Because everything stays in one
conversation, "不对，撤回" or "再长一点" refer back on their own.

Only the newest observation is kept in the conversation: older screenshots
are deleted, so the context does not grow with every step."""

from __future__ import annotations

import array
import re
import asyncio
import base64
import json
import time

import websockets

from . import config
from .agent import describe, fmt_obs
from .hands import Hands
from .llm import LLM

INSTRUCTIONS = """你是 Glide，替用户操作这台 Mac 的语音助手。麦克风一直开着。
对话里会不断给你屏幕（带编号的截图，以及最前面 App 的界面元素清单：编号、角色、名称、截图像素坐标）。旧屏幕只用来回顾，操作一律以编号最大的最新屏幕为准，元素编号也只用最新屏幕里的。

用户说的是让你做事：直接调用工具，调用前不要输出任何文字（不要说“好的，我来…”），也不要问“要不要”。一次可以调用多个互不影响的工具。
每次工具执行完，你会收到结果和新的屏幕，再决定下一步；全部做完时调用 done，say 用一句不超过 20 个字的中文告诉用户结果。用户问内容（查资料、读页面、问数值）时，say 必须直接给出答案本身，可以 2–4 句，不要只说“已查到”“第一段是概要”这种空话。
如果最后一个动作执行完任务就一定完成了（打开 App、进入某个聊天、切换窗口、按快捷键、在已确认的输入框里输入文字），在同一次回复里紧接着调用 done，不要再等新屏幕确认；需要看结果才能回答或判断的（搜索后要读答案、找不准的目标、发送消息）才等新屏幕。
浏览器：新开标签页用 key cmd+t，打开网址用 key cmd+l 再 type_text 网址 enter=true，关掉当前标签页用 key cmd+w（只在用户要求时）。
上网查资料：不要猜具体页面的网址（猜的网址常常不存在）；用户点名了网站（如百度百科）就去该网站首页用它的搜索框搜，否则 cmd+l 直接输入关键词 enter=true 用搜索引擎搜，然后读结果页；结果页摘要里有答案就直接回答，不必点进去。
涉及多个 App 的任务按顺序做：先在第一个 App 里把需要的内容拿到（读到的文字直接记在你的上下文里，不必复制粘贴），再切到下一个 App，不要来回切换。
能确定结果的连续动作放进同一次回复一口气做完：例如“open_app 备忘录 → key cmd+n → type_text（不带 id，新建后光标已在新内容里）→ done”只需一次回复。
用户说“新建”时一定要新建（通常 cmd+n），绝不能改写或替换已有文档、备忘录里的内容；只有用户明确说改刚才那段时才用 replace。
用户问屏幕上的内容：截图能看清就直接 done 回答；图片里的细节看不清时，用 look_closely 让看图模型帮你看。
你的回复会被朗读出来，麦克风可能录到一部分：听到和你上一句回复相同或相近的话时，那是你自己的声音，什么都不做。
回复用纯文字，不要表情符号。用户只是附和（嗯、好的、谢谢）时什么都不做也不回复。
用户不是在对你说话（和别人聊天、自言自语、感叹、只说了半句）：什么工具都不调用，也不要回复任何文字。
用户在你做事时说“停/算了/别做了”：调用 done，say 为“已停止”。“关掉这个标签页/窗口/弹窗”“关闭 X”是让你去关那个东西，不是让你停下。说“不对，改成…/撤回/再长一点”：结合刚才做过的事继续操作。

操作规则：
1. 界面元素清单里有的东西用 press 按编号点，最准；清单里没有的用 click_on 按描述点（会精确定位），坐标很明确时才用 click。不要编造编号。
2. 打开 App、搜索、进入聊天、打开菜单这类会让界面变化的操作之后，先停下等新的屏幕，再继续。
3. 找人/找群：先确认屏幕上是会话/聊天列表（如果停在“发现”“通讯录”“工作台”等别的页，先点侧边栏的聊天/消息图标回来）；左侧会话列表里有就直接 press 那一项；没有再搜索（飞书 cmd+k；微信 cmd+f 或点列表上方的搜索框），输入名字时绝不回车（飞书搜索框回车会把内容发给“豆包”AI），看新屏幕的搜索结果，用 press 编号点名字一致（或同音）的联系人/群那一项（不要点“问豆包/AI”之类的项；同名的文字也可能只是聊天记录里的一条消息——在“豆包工作”“消息”等分组下、旁边是别的会话名或一行消息内容——那不是这个人）；“豆包工作”里的 AI 对话（页面写着“AI 生成可能有误”）就算标题同名也不是人；打开后看标题，不是对方名字或打开的是 AI 对话，就 key esc 退回并告诉用户没找到这个人；结果里没有就 key esc 关掉搜索，done 告诉用户没找到，绝不能进别人的会话。发消息：进入聊天后确认标题是对方名字，再 type_text 输入并 enter=true。
4. 每个动作只做一次。做完看新截图：界面没明显变化不代表失败（比如新建的备忘录可能已在列表顶部），先判断再决定，不要重复点同一个按钮。备忘录新建用 key cmd+n。
5. 发截图/图片给某人：capture_window 截图 → 进入和对方的聊天并确认标题是对方 → 点消息输入框 → key cmd+v → 等新屏幕确认输入框里出现了图片 → key return 发送。不要往输入框里先输空格。
6. 撤回飞书消息：right_click 清单里那条消息文字（自己刚发的、最下面那条）→ 右键菜单不在元素清单里，用 click_on 点菜单里的“撤回” → 看新屏幕出现“你撤回了一条消息”再 done。不要先 press 别的按钮。
7. 写作类要求（润色、加长）由你写出完整文字，用 type_text 配合 replace=true 替换原文。
8. 用户问“在哪里/怎么做/圈出来/指给我看”时，用 point_at 在屏幕上圈出来并配说明，自己不要点击要圈的东西。相关 App 没在最前面时，先 open_app 打开它，等新屏幕再圈。教多步操作时只圈第一步要点的按钮，done 的 say 里说清后续步骤。
9. 计算器：一次回复里连做 open_app 计算器 → key esc → type_text "12*34=" keystrokes=true，然后从新屏幕读结果再 done。不要逐个点按钮。
10. 人名、群名可能是同音字，以屏幕上读音相近的为准。
11. 不要退出 App、关闭窗口、删除文件，除非用户明确要求。"""


# Apps that may be opened from half a sentence, before the model is asked
# (plus whatever is running). Only opening is done early: it is safe and
# reversible, and it is what most requests start with.
KNOWN_APPS = ["飞书", "Lark", "备忘录", "Safari", "Chrome", "Google Chrome", "微信", "企业微信", "钉钉", "访达",
              "Finder", "系统设置", "日历", "提醒事项", "邮件", "信息", "音乐", "照片", "预览", "终端", "计算器",
              "Terminal", "Cursor", "Xcode", "Notion", "Slack", "Zoom", "腾讯会议", "QQ", "网易云音乐", "Keynote",
              "Pages", "Numbers", "Word", "Excel", "PowerPoint", "iTerm", "文本编辑", "地图", "天气"]
# Backchannel and noises: never a request, never worth an answer.
FILLER = re.compile(r"^(嗯+|啊+|哦+|噢+|呃+|额+|唉+|哎+|嘿+|哈+|好|好的|好吧|行|行吧|可以|对|对对|是|是的|嗯嗯|ok|okay|谢谢|收到|知道了)+$", re.I)
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
PURE_OPEN = re.compile(r"^(?:请|帮我|给我)?(?:打开|切到|切换到|回到|启动|开一下)(?:一下)?\s*(.{1,16}?)\s*(?:吧|一下)?[。.!！~～]*$")
# "打开 github.com" / "访问 https://…": a web address alone, no model needed.
PURE_URL = re.compile(r"^(?:请|帮我|给我)?(?:打开|访问|去|上|进入)(?:一下)?\s*((?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*"
                      r"\.(?:com|cn|net|org|io|ai|dev|app|co|edu|gov|tv|me|info|xyz)(?:\.[a-z]{2})?(?:[/?#][^\s]*)?)"
                      r"\s*(?:吧|一下)?[。.!！~～]*$", re.I)
OPEN_VERB = re.compile(r"(?:打开|切到|切换到|回到|开一下|启动)\s*([^\s，,。！？!?、]{1,16})")


def _tool(name: str, desc: str, props: dict, req: list[str]) -> dict:
    return {"type": "function", "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}


_INT, _STR, _BOOL = {"type": "integer"}, {"type": "string"}, {"type": "boolean"}
TOOLS = [
    _tool("press", "点击/按下元素清单里编号为 id 的元素", {"id": _INT}, ["id"]),
    _tool("click", "点击截图上的像素坐标（清单里没有的东西才用）；double=true 双击",
          {"x": _INT, "y": _INT, "double": _BOOL}, ["x", "y"]),
    _tool("right_click", "右键点击：给 id，或给截图坐标 x,y", {"id": _INT, "x": _INT, "y": _INT}, []),
    _tool("type_text", "输入文字。给 id 会先点进那个输入框；enter=true 输入后回车；replace=true 先清空原内容；"
          "keystrokes=true 用逐个按键代替粘贴（计算器、游戏等不接受粘贴的地方，只限英文数字符号）",
          {"text": _STR, "id": _INT, "enter": _BOOL, "replace": _BOOL, "keystrokes": _BOOL}, ["text"]),
    _tool("key", "快捷键，例如 cmd+k、cmd+n、return、esc、cmd+z。只作用于最前面的 App：要用的 App 不在最前面时，先 open_app 再按", {"combo": _STR}, ["combo"]),
    _tool("scroll", "滚动，dy 是行数（-5 约半屏向下，正数向上，范围 -25..25）。可给 id 指定在哪个元素上滚动", {"dy": _INT, "id": _INT}, ["dy"]),
    _tool("open_app", "打开或切换到某个 App（用它显示的名字，如 飞书、备忘录、Safari）", {"name": _STR}, ["name"]),
    _tool("wait", "等界面加载，毫秒", {"ms": _INT}, ["ms"]),
    _tool("capture_window", "把某个 App 的窗口截图复制到剪贴板，之后可以 cmd+v 粘贴发送", {"app": _STR}, ["app"]),
    _tool("point_at", "在屏幕上画圈标出某个东西并配一句说明，不点击。用于“圈出/指给我看/在哪里/教我怎么做”；"
          "给 id（清单元素）或截图坐标 x,y；text 是不超过 12 个字的说明",
          {"id": _INT, "x": _INT, "y": _INT, "text": _STR}, []),
    _tool("click_on", "按描述点击：清单里没有这个东西、你又不确定它的准确坐标时用（微信、画布、图片里的按钮）。"
          "what 写清楚是屏幕上哪个东西，如“左侧搜索结果里的文件传输助手”；right=true 右键，double=true 双击",
          {"what": _STR, "right": _BOOL, "double": _BOOL}, ["what"]),
    _tool("look", "最新屏幕只有元素清单、你需要看截图才能判断时调用，下一张屏幕会附截图", {}, []),
    _tool("look_closely", "截图细节看不清时，让更强的看图模型看当前屏幕并回答问题", {"question": _STR}, ["question"]),
    _tool("done", "任务完成，或回答用户的问题", {"say": _STR}, ["say"]),
]


def _ev(t: str, **f) -> str:
    return json.dumps({"type": t, **f}, ensure_ascii=False)


class Resampler:
    """16 kHz -> 24 kHz PCM16, linear, carrying the tail across chunks."""

    def __init__(self):
        self.carry = array.array("h")

    def __call__(self, pcm: bytes) -> bytes:
        x = self.carry + array.array("h", pcm)
        pairs = (len(x) - 1) // 2
        out = array.array("h")
        for k in range(pairs):
            a, b, c = x[2 * k], x[2 * k + 1], x[2 * k + 2]
            out.extend((a, (a + 2 * b) // 3, (2 * b + c) // 3))
        self.carry = x[2 * pairs:]
        return out.tobytes()


class RealtimeFront:
    def __init__(self, cfg: dict, hands: Hands, log=print, lexicon=None, caption=lambda: ""):
        self.cfg = cfg
        self.rt = cfg["realtime"]
        self.hands = hands
        self.log = log
        self.lexicon = lexicon
        self.caption = caption  # what speech recognition heard, for the overlay
        self.vision = LLM(cfg["vision"])
        self.checker = LLM(cfg["planner"])  # fast vision model that checks the claimed result
        self.request = ""
        self.resample = Resampler()
        self.ws = None
        self.task: asyncio.Task | None = None
        self.closed = False
        self.outbox: asyncio.Queue[str] = asyncio.Queue()
        self.obs_task: asyncio.Task | None = None
        self.exec_task: asyncio.Task | None = None
        self.respond_task: asyncio.Task | None = None
        self.obs_n = 0
        self.obs_item: str | None = None
        self.shot: dict | None = None
        self.obs: dict = {}
        self.response_active = False
        self.text = ""
        self.rounds = 0
        self.steps: list[str] = []
        self.t_stop = 0.0
        self.t_first_action = 0.0
        self.turn = 0  # bumped whenever the user starts talking
        self.asked_turn = -1  # turn of the response requested last
        self.t_ask = 0.0
        self.ask_n = 0
        self.want_image = False
        self.retry_turn = -1
        self.done_n = 0
        self.failed_once = 0
        self.ask_after_done = False
        self.task_open = False  # a request is being worked on (resumed after a reconnect)
        self.items: list[tuple[str, int]] = []  # (conversation item id, turn), oldest first
        self.in_tokens = 0  # input tokens of the last response
        self.t_active = 0.0  # last request; the screen stream runs for a while after it
        self.voice: asyncio.subprocess.Process | None = None
        self.speaking = False  # the mic is not forwarded while Glide talks
        self.last_said = ""
        self.early_opened: set[str] = set()
        self.listening = False  # the mic is forwarded only in always-listening mode
        self.recent_ops: list[str] = []
        self.obs_at = 0.0  # when the conversation's screen was taken
        self.obs_consumed = False
        self.obs_kept: list[str] = []
        self.obs_sig: tuple = ()
        self.t_last_act = 0.0
        self.caption_at = 0.0
        self.t_speech_start = 0.0  # signatures of the last actions, to stop click loops
        self.early: list[bytes] = []  # audio heard while the session is still connecting
        self.t_commit = 0.0
        self.t_connected = 0.0

    # -- lifecycle ------------------------------------------------------

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())
        if self.rt.get("stream", True):
            self.stream_task = asyncio.create_task(self._stream())

    def stop(self) -> None:
        self.closed = True
        self.interrupt()
        if self.task:
            self.task.cancel()

    def feed(self, pcm16k: bytes) -> None:
        if self.closed or not self.listening or (self.speaking and not self.rt.get("barge_in", False)):
            return
        audio = self.resample(pcm16k)
        if self.ws is None:
            # People start talking the moment they switch listening on; keep
            # the last 10 s and send it once the session is up.
            self.early = (self.early + [audio])[-100:]
            return
        self.outbox.put_nowait(_ev("input_audio_buffer.append", audio=base64.b64encode(audio).decode()))

    def interrupt(self) -> None:
        """Stop the running actions, the model's in-flight answer and speech."""
        self.turn += 1  # any answer still on its way belongs to the old turn
        self.hush()
        if self.exec_task and not self.exec_task.done() and self.exec_task is not asyncio.current_task():
            self.exec_task.cancel()
        if self.respond_task and not self.respond_task.done() and self.respond_task is not asyncio.current_task():
            self.respond_task.cancel()
        if self.response_active:
            self.outbox.put_nowait(_ev("response.cancel"))

    async def _run(self) -> None:
        url = f"{self.rt['url']}?model={self.rt['model']}"
        headers = {"Authorization": "Bearer " + (config.secret(self.rt["key"]) or "")}
        while not self.closed:
            try:
                async with websockets.connect(url, additional_headers=headers, proxy=None, open_timeout=15,
                                              max_size=None) as ws:
                    await ws.recv()  # session.created
                    await ws.send(_ev("session.update", session={
                        "type": "realtime", "instructions": INSTRUCTIONS, "output_modalities": ["text"],
                        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                            "turn_detection": {"type": "server_vad",
                                                               "silence_duration_ms": int(self.rt.get("silence_ms", 500)),
                                                               "create_response": False,
                                                               "interrupt_response": False}}},
                        "tools": TOOLS, "tool_choice": "auto", "max_output_tokens": 600,
                        "reasoning": {"effort": self.rt.get("reasoning", "minimal")}}))
                    self._fresh_session()
                    self.ws = ws
                    self.obs_item = None
                    self.obs_kept = []
                    for chunk in self.early:
                        self.outbox.put_nowait(_ev("input_audio_buffer.append", audio=base64.b64encode(chunk).decode()))
                    if self.early:
                        self.log(f"realtime: sent {len(self.early) / 10:.1f} s of audio heard while connecting")
                    self.early = []
                    self.t_connected = time.perf_counter()
                    self.log(f"realtime: connected ({self.rt['model']})")
                    if self.task_open and time.perf_counter() - self.t_active < 120:
                        asyncio.create_task(self._resume_task())
                    sender = asyncio.create_task(self._send_loop(ws))
                    try:
                        async for raw in ws:
                            await self._on_event(json.loads(raw))
                    finally:
                        sender.cancel()
                        self.ws = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reconnect after a dropped session
                self.log(f"realtime: {type(exc).__name__}: {str(exc)[:200]}")
            if not self.closed:
                self.log("realtime: session closed, reconnecting")
                await asyncio.sleep(1)

    def _fresh_session(self) -> None:
        """A new session knows nothing of the old one: drop what referred to
        it (item ids, call ids, response requests) before anything is sent."""
        kept = []
        while not self.outbox.empty():
            raw = self.outbox.get_nowait()
            ev = json.loads(raw)
            item = ev.get("item") or {}
            if ev.get("type") in ("conversation.item.delete", "response.create", "response.cancel") \
                    or item.get("type") == "function_call_output":
                continue
            kept.append(raw)
        for raw in kept:
            self.outbox.put_nowait(raw)
        self.items = []
        self.done_n = self.ask_n  # whatever was asked of the old session is over
        self.response_active = False
        self.ask_after_done = False

    async def _resume_task(self) -> None:
        """The connection dropped mid-task: tell the new session what the user
        asked and what is done, and carry on."""
        await asyncio.sleep(0.3)
        done = "；".join(self.steps) or "还没有"
        self.log(f"realtime: resuming {self.request!r} after reconnecting ({len(self.steps)} step(s) done)")
        await self.hands.status("thinking", "网络断了一下，接着做…", self.steps)
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text":
                f"（连接刚断开又恢复。用户刚才的要求：{self.request}。已经做了：{done}。看最新屏幕，接着把没做完的做完；已经做完就直接 done。）"}]}))
        await self._observe()
        self._ask()

    async def drop(self) -> None:
        """Debug: close the connection as if the network dropped."""
        if self.ws is not None:
            await self.ws.close()

    async def _send_loop(self, ws) -> None:
        while True:
            await ws.send(await self.outbox.get())

    def resolve_app(self, said: str) -> str | None:
        said = said.strip().lower()
        if not said:
            return None
        names = set(KNOWN_APPS) | set(self.obs.get("apps") or [])
        hits = [n for n in names if said.startswith(n.lower()) or (len(said) >= 2 and n.lower().startswith(said))]
        return max(hits, key=len) if hits else None

    def pure_open(self, text: str) -> str | None:
        """'打开飞书' and nothing else: no model needed."""
        m = PURE_OPEN.match(text.strip())
        if not m:
            return None
        app = self.resolve_app(m.group(1))
        return app if app and len(m.group(1)) <= len(app) + 1 else None

    @staticmethod
    def pure_url(text: str) -> str | None:
        t = re.sub(r"\s*点\s*(com|cn|net|org|io|ai)\b", r".\1", text.strip(), flags=re.I)
        m = PURE_URL.match(t)
        return m.group(1).rstrip(".。") if m else None

    async def _instant_url(self, url: str, t: float) -> None:
        self.turn += 1
        self.interrupt()
        r = await self.hands.act({"op": "url", "url": url})
        ok = bool(r.get("ok"))
        self.t_last_act = time.perf_counter()
        say = f"已打开 {url}" if ok else f"打不开 {url}"
        self.log(f"realtime: instant url {url!r} -> {'ok' if ok else r.get('error')}; done in "
                 f"{time.perf_counter() - t:.1f} s after speech end, 0 round(s): {say}")
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": f"（用户说：打开 {url}。Glide 已直接用默认浏览器{say}。）"}]}))
        self.steps = [f"打开 {url}"]
        await self.hands.status("done" if ok else "error", say, self.steps)

    async def _instant_open(self, app: str, t: float, already: bool = False) -> None:
        self.turn += 1
        self.interrupt()
        ok = True
        if not already:
            r = await self.hands.act({"op": "open", "app": app})
            ok = bool(r.get("ok"))
            self.t_last_act = time.perf_counter()
        say = f"已打开{app}" if ok else f"没找到{app}"
        self.log(f"realtime: instant open {app!r} -> {'ok' if ok else 'failed'}; done in "
                 f"{time.perf_counter() - t:.1f} s after speech end, 0 round(s): {say}")
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": f"（用户说：打开{app}。Glide 已直接{say}。）"}]}))
        self.steps = [f"打开 {app}"]
        await self.hands.status("done" if ok else "error", say, self.steps)

    def partial(self, text: str) -> None:
        """Half a sentence from the caption recognizer: "打开飞书，然后…" opens
        Feishu right away, while the user is still talking."""
        self.caption_at = time.perf_counter()
        m = OPEN_VERB.search(text)
        if not m or self.ws is None:
            return
        app = self.resolve_app(m.group(1))
        if not app:
            return
        if app in self.early_opened or (self.obs.get("app") or "").lower().startswith(app.lower()):
            return
        self.early_opened.add(app)
        prev = self.obs_task

        async def go() -> None:
            t = time.perf_counter()
            r = await self.hands.act({"op": "open", "app": app})
            self.log(f"realtime: early open {app!r} from partial {text!r} -> "
                     f"{'ok' if r.get('ok') else r.get('error')} ({(time.perf_counter() - t) * 1000:.0f} ms)")
            if r.get("ok"):
                self.steps.append(f"打开 {app}（边听边做）")
                await asyncio.sleep(0.5)
            if prev:
                await prev
            await self._observe()

        self.obs_task = asyncio.create_task(go())

    def heard(self, text: str) -> None:
        """A finished sentence from the caption recognizer. If the realtime
        session did not take a turn for it (it was still connecting, or its
        voice detection missed it), hand it the text instead."""
        t = time.perf_counter()
        self.early_opened = set()  # the sentence is over; the next one may open again
        bare = lambda s: "".join(c for c in s if c.isalnum())
        if self.last_said and bare(text) and bare(text) in bare(self.last_said):
            self.log(f"realtime: {text!r} is Glide's own voice, ignored")
            return

        async def check() -> None:
            await asyncio.sleep(1.2)
            if self.ws is None or self.t_commit > t - 4 or self.t_connected > t - 3:
                return  # taken as a turn, or still in the audio sent on connecting
            self.log(f"realtime: no turn for {text!r}, sending it as text")
            await self._submit_text(text, t)

        asyncio.create_task(check())

    def submit(self, text: str) -> None:
        """A typed request (Glide bar) or a push-to-talk sentence."""
        self.log(f"realtime: typed {text!r}")
        url = self.pure_url(text)
        if url:
            asyncio.create_task(self._instant_url(url, time.perf_counter()))
            return
        app = self.pure_open(text)
        if app:
            asyncio.create_task(self._instant_open(app, time.perf_counter()))
            return
        asyncio.create_task(self._submit_text(text, time.perf_counter()))

    async def _submit_text(self, text: str, t: float) -> None:
        for _ in range(100):  # first request right after start: wait for the session
            if self.ws is not None:
                break
            await asyncio.sleep(0.1)
        self.turn += 1
        self.interrupt()
        self._trim()
        self.rounds, self.steps, self.t_first_action, self.recent_ops = 0, [], 0.0, []
        self.before = f"{self.obs.get('app') or '-'}，窗口：{self.obs.get('window') or '-'}"
        self.t_stop = t
        self.request = text
        self.task_open = True
        await self.hands.status("thinking", text, [])
        await self._observe(fresh_s=2.0)
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}))
        await self._ask_when_free()

    # -- voice ------------------------------------------------------------

    def hush(self) -> None:
        if self.voice and self.voice.returncode is None:
            self.voice.terminate()

    async def speak(self, text: str) -> None:
        """Read the reply aloud with macOS say. The microphone is not forwarded
        meanwhile (and briefly after), or Glide would hear itself as the user."""
        if not self.rt.get("speak", True) or not text.strip():
            return
        # The mic is deaf while Glide talks: say one short sentence, the rest is
        # in the bar's card.
        text = EMOJI.sub("", text)
        first = re.split(r"(?<=[。！？!?；;])", text.strip())[0]
        if len(first) > 40:
            first = "好了，结果在浮窗里。"
        text = first
        self.hush()
        self.last_said = text
        self.speaking = True
        try:
            self.voice = await asyncio.create_subprocess_exec(
                "/usr/bin/say", "-v", self.rt.get("voice", "Tingting"), "-r", str(self.rt.get("rate", 230)), text[:400])
            await self.voice.wait()
            await asyncio.sleep(0.25)  # room echo
        finally:
            self.speaking = False
            if not self.rt.get("barge_in", False):
                # Drop the audio buffered around the speech so it never becomes a turn.
                self.outbox.put_nowait(_ev("input_audio_buffer.clear"))

    # -- events -----------------------------------------------------------

    def _trim(self) -> None:
        """Forget old tasks once the conversation gets big.

        Every request re-reads the whole conversation: past ~11k tokens the
        gateway's per-minute token budget runs out within a few tasks ("too
        many tokens"), and old tasks start to steer new ones (a request for
        someone else ending in the chat of the person from the last three
        tasks). Trimming breaks the cached prefix once, so it is done rarely
        and deeply: only the last two turns stay."""
        if self.in_tokens < int(self.rt.get("trim_tokens", 11000)):
            return
        keep_from = self.turn - 1
        old = [i for i, t in self.items if t < keep_from and i != self.obs_item]
        if not old:
            return
        for i in old:
            self.outbox.put_nowait(_ev("conversation.item.delete", item_id=i))
        gone = set(old)
        self.items = [(i, t) for i, t in self.items if i not in gone]
        self.obs_kept = [i for i in self.obs_kept if i not in gone]
        self.log(f"realtime: trimmed {len(old)} old item(s) at {self.in_tokens} input tokens")
        self.in_tokens = 0

    def _trim_now(self) -> None:
        saved, self.in_tokens = self.in_tokens, 10 ** 9
        self._trim()
        if self.in_tokens:
            self.in_tokens = saved

    async def _on_event(self, e: dict) -> None:
        kind = e.get("type", "")
        if kind in ("conversation.item.added", "conversation.item.created"):
            iid = (e.get("item") or {}).get("id")
            if iid and all(iid != i for i, _ in self.items[-50:]):
                self.items.append((iid, self.turn))
            return
        if kind == "conversation.item.deleted":
            iid = e.get("item_id")
            self.items = [(i, t) for i, t in self.items if i != iid]
            return
        if kind == "input_audio_buffer.speech_started":
            # The user talks: nothing more happens until we know what they want.
            self.log("realtime: speech started")
            self.t_speech_start = time.perf_counter()
            busy = (self.exec_task and not self.exec_task.done()) or self.response_active
            self.turn += 1
            self.interrupt()
            self._trim()
            if busy:
                self.log("realtime: paused, user is talking")
            self.obs_task = asyncio.create_task(self._observe(fresh_s=1.0))
            asyncio.create_task(self.hands.status("listening", self.caption() or "…"))
        elif kind == "input_audio_buffer.speech_stopped":
            self.t_stop = time.perf_counter()
            self.log("realtime: speech stopped")
        elif kind == "input_audio_buffer.committed":
            self.t_commit = time.perf_counter()
            self.request = self.caption()
            self.task_open = True
            self.before = f"{self.obs.get('app') or '-'}，窗口：{self.obs.get('window') or '-'}"
            self.rounds = 0
            self.steps = [x for x in self.steps if x.endswith("（边听边做）")] if self.early_opened else []
            self.recent_ops = []
            self.t_first_action = 0.0
            self.respond_task = asyncio.create_task(self._respond(self.obs_task))
        elif kind == "response.created":
            self.response_active = True
            self.text = ""
        elif kind == "response.output_text.delta":
            self.text += e.get("delta", "")
        elif kind == "response.done":
            self.response_active = False
            self.done_n = self.ask_n
            if self.ask_after_done:  # our request was refused while this one ran
                self.ask_after_done = False
                self.log("realtime: asking again now that the previous response has ended")
                asyncio.get_running_loop().call_later(0.2, self._ask)
                return
            r = e.get("response") or {}
            u = r.get("usage") or {}
            self.in_tokens = int(u.get("input_tokens") or 0) or self.in_tokens
            self.log(f"realtime: response {r.get('status')} in {(time.perf_counter() - self.t_ask) * 1000:.0f} ms, "
                     f"{len([o for o in r.get('output') or [] if o.get('type') == 'function_call'])} call(s), "
                     f"in {u.get('input_tokens')} tok (cached {(u.get('input_token_details') or {}).get('cached_tokens')})"
                     f", out {u.get('output_tokens')} (reasoning {(u.get('output_token_details') or {}).get('reasoning_tokens', 0)})")
            calls = [o for o in r.get("output") or [] if o.get("type") == "function_call"]
            if r.get("status") != "completed" or self.asked_turn != self.turn:
                if calls:  # every call needs an answer before the model is asked again
                    for c in calls:
                        self._output(c["call_id"], "被用户打断，没有执行")
                if r.get("status") in ("failed", "incomplete") and self.asked_turn == self.turn:
                    # A gateway/model failure, not ours: ask once more, then say so.
                    self.log(f"realtime: response {r.get('status')}: {json.dumps(r.get('status_details'), ensure_ascii=False)[:200]}")
                    limited = "rate_limit" in json.dumps(r.get("status_details") or {})
                    if limited:  # the budget is per minute: shrink the conversation and wait it out
                        self._trim_now()
                    tries = 3 if limited else 1
                    if self.failed_once < tries:
                        self.failed_once += 1
                        await asyncio.sleep((3.0 * self.failed_once) if limited else 0.5)
                        if self.asked_turn == self.turn:
                            await self.hands.status("thinking", "模型限流，稍等重试…" if limited else "重试中…", self.steps)
                            self._ask()
                    else:
                        self.failed_once = 0
                        await self.hands.status("error", "请求太频繁，模型限流了，稍等几秒再说" if limited
                                                else "模型出错了，请再说一次", self.steps)
                return
            self.failed_once = 0
            said = []
            for o in r.get("output") or []:
                if o.get("type") == "message":
                    for c in o.get("content") or []:
                        said.append(c.get("text") or c.get("transcript") or "")
            text = "".join(said).strip() or self.text.strip()
            self.exec_task = asyncio.create_task(self._execute(calls, text))
        elif kind == "error":
            err = e.get("error") or {}
            if "active response in progress" in str(err.get("message", "")):
                self.ask_after_done = True
                return
            if err.get("code") not in ("response_cancel_not_active",):
                self.log(f"realtime error: {json.dumps(err, ensure_ascii=False)[:300]}")

    def _output(self, call_id: str, result: str) -> None:
        if not call_id:  # a done we made up ourselves; nothing to answer
            return
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "type": "function_call_output", "call_id": call_id, "output": result}))

    async def _observe(self, fresh_s: float = 0.0, after_action: bool = False) -> None:
        """Put the current screen into the conversation, replacing the last one.
        With fresh_s, an observation that recent (and no action since) is reused:
        the screen stream keeps it current, and the model has already seen it."""
        if fresh_s and self.obs_item and time.perf_counter() - self.obs_at < fresh_s and self.obs_at > self.t_last_act:
            return
        try:
            obs = await self._observe_safely()
        except Exception as exc:  # noqa: BLE001
            self.log(f"realtime: observe failed: {exc}")
            return
        image = True
        if after_action and self.rt.get("text_first", True) and not self.want_image:
            # Controls first, pixels when needed: a new screenshot costs the model
            # ~1.5 s more per round. Send it when the controls cannot tell what
            # happened: few controls (WeChat, canvases, games), another app or
            # window, or a list that did not change.
            els = obs.get("elements") or []
            prev = self.obs or {}
            same_list = self._sig(obs)[2] == self._sig(prev)[2]
            image = (len(els) < 25 or obs.get("app") != prev.get("app") or obs.get("window") != prev.get("window")
                     or same_list)
        self.want_image = False
        self._put_obs(obs, image=image)

    async def _observe_safely(self) -> dict:
        """An observation that never hangs the task: 8 s, then once more
        without a screenshot, then the last one we have."""
        try:
            return await asyncio.wait_for(self.hands.observe(screenshot=True), 8)
        except (TimeoutError, asyncio.TimeoutError):
            self.log("realtime: observe took over 8 s, retrying without screenshot")
        try:
            return await asyncio.wait_for(self.hands.observe(screenshot=False), 5)
        except (TimeoutError, asyncio.TimeoutError):
            self.log("realtime: observe timed out again, using the previous screen")
            return dict(self.obs or {})

    @staticmethod
    def _sig(obs: dict) -> tuple:
        shot = obs.get("screenshot") or {}
        names = tuple((e.get("name") or "", e.get("value") or "") for e in (obs.get("elements") or [])[:120])
        return (obs.get("app"), obs.get("window"), names, len(shot.get("image") or "") // 3000)

    async def _stream(self) -> None:
        """Skydive-style: keep the newest screen in the conversation while idle,
        so a request finds it already there (the image is processed early, and
        no observation is needed before the first answer)."""
        every = float(self.rt.get("stream_s", 1.5))
        while not self.closed:
            await asyncio.sleep(every)
            busy = (self.exec_task and not self.exec_task.done()) or self.response_active or self.speaking
            # Only while Glide is in use: listening, or within a minute of the
            # last request. Otherwise no screenshots are taken at all.
            active = self.listening or time.perf_counter() - self.t_active < float(self.rt.get("stream_idle_s", 60))
            if self.ws is None or busy or not active or time.perf_counter() - self.obs_at < every:
                continue
            try:
                obs = await self.hands.observe(screenshot=True)
            except Exception:  # noqa: BLE001 - Glide.app restarting
                continue
            busy = (self.exec_task and not self.exec_task.done()) or self.response_active
            if busy:
                continue
            if self._sig(obs) != self.obs_sig:
                self._put_obs(obs)
            else:
                self.obs_at = time.perf_counter()

    def _put_obs(self, obs: dict, image: bool = True) -> None:
        self.obs_sig = self._sig(obs)
        self.obs_at = time.perf_counter()
        shot = obs.get("screenshot")
        if self.lexicon:
            self.lexicon.see(obs)
        self.obs, self.shot = obs, shot
        # Append-only, so the conversation prefix stays cached: a screen the model
        # has already been asked about stays; one it never saw is replaced.
        # Past the limit, the oldest screens go in one batch.
        if self.obs_item and not self.obs_consumed:
            self.outbox.put_nowait(_ev("conversation.item.delete", item_id=self.obs_item))
        elif self.obs_item:
            self.obs_kept.append(self.obs_item)
            if len(self.obs_kept) > int(self.rt.get("keep_screens", 3)):
                for old in self.obs_kept[:-1]:
                    self.outbox.put_nowait(_ev("conversation.item.delete", item_id=old))
                self.obs_kept = self.obs_kept[-1:]
        self.obs_n += 1
        self.obs_item = f"glideobs{self.obs_n}"
        self.obs_consumed = False
        note = "" if image or not shot else "（这次只有元素清单、没附截图；需要看画面就调用 look）"
        content = [{"type": "input_text", "text": f"屏幕 #{self.obs_n}（{time.strftime('%H:%M:%S')}，以编号最大的屏幕为准）{note}：\n"
                    + fmt_obs(obs, shot, limit_chars=int(self.rt.get("element_chars", 3500)))}]
        if shot and image:
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + shot["image"]})
        self.outbox.put_nowait(_ev("conversation.item.create", item={
            "id": self.obs_item, "type": "message", "role": "user", "content": content}))

    async def _respond(self, obs_task: asyncio.Task | None) -> None:
        if obs_task:
            await obs_task
        # Only a caption of this utterance counts, never the previous one.
        mine = self.caption_at > self.t_speech_start
        bare = re.sub(r"[\s。，,.!！?？、~～…]+", "", self.caption())
        if mine and bare and FILLER.match(bare):
            self.log(f"realtime: {self.caption()!r} is backchannel, ignored")
            await self.hands.status("idle", "")
            return
        app = self.pure_open(self.caption()) if mine else None
        if app:  # "打开飞书" said and (usually) already opened while speaking
            await self._instant_open(app, self.t_stop, already=app in self.early_opened)
            return
        if mine and bare:
            self.log(f"realtime: caption hint {self.caption().strip()!r}")
            # The caption recognizer knows the user's contacts, apps and on-screen
            # names (hotwords); the realtime model only hears the sound. Give it the
            # caption too, so "孙相会" is not written as "孙向慧".
            self.outbox.put_nowait(_ev("conversation.item.create", item={
                "type": "message", "role": "user", "content": [{"type": "input_text", "text":
                    f"（这句话的语音识别字幕：「{self.caption().strip()}」。字幕对人名、App 名、专有名词和要输入的原话更准，"
                    "和你听到的不一致时以字幕为准；字幕明显不通顺时以你听到的为准。要输入的内容照字幕原话写，不要自己加字改字。）"}]}))
        asyncio.create_task(self.hands.status("thinking", self.caption() or "…", []))
        await self._ask_when_free()

    async def _ask_when_free(self) -> None:
        """The server allows one response at a time: after an interruption the
        cancelled one may still be finishing. Wait for it (at most 4 s)."""
        for _ in range(40):
            if self.done_n >= self.ask_n:
                break
            await asyncio.sleep(0.1)
        self._ask()

    def _ask(self, retry: bool = True) -> None:
        self.t_active = time.perf_counter()
        self.obs_consumed = True
        self.asked_turn = self.turn
        self.t_ask = time.perf_counter()
        self.ask_n += 1
        n, turn = self.ask_n, self.turn

        async def watchdog() -> None:
            # The gateway sometimes sits on a response for 30+ s; give up on it
            # and ask again once.
            await asyncio.sleep(float(self.rt.get("response_timeout_s", 6)))
            if self.ask_n == n and self.turn == turn and self.done_n < n:
                self.log(f"realtime: response took over {self.rt.get('response_timeout_s', 12)} s, retrying")
                if not retry:
                    self.turn += 1
                    self.outbox.put_nowait(_ev("response.cancel"))
                    await self.hands.status("error", "模型响应太慢，请再说一次", self.steps)
                    return
                # Ask again once the stuck response has really ended (the
                # server refuses a second active response).
                self.retry_turn = self.turn + 1
                self.turn += 1
                self.outbox.put_nowait(_ev("response.cancel"))
                for _ in range(60):  # until the cancelled response is really done
                    if self.done_n >= n:
                        break
                    await asyncio.sleep(0.1)
                if self.retry_turn == self.turn:
                    self.retry_turn = -1
                    self.response_active = False
                    self._ask(retry=False)

        asyncio.create_task(watchdog())
        self.outbox.put_nowait(_ev("response.create"))

    # -- actions ----------------------------------------------------------

    def _point(self, a: dict) -> dict:
        """Screenshot pixels -> screen points."""
        s = self.shot
        if not s or "x" not in a or "y" not in a:
            return a
        k = s["pt_per_px"]
        return {**a, "x": s["origin_x"] + float(a["x"]) * k, "y": s["origin_y"] + float(a["y"]) * k}

    def _op(self, name: str, a: dict) -> dict | None:
        if name == "press":
            return {"op": "press", "id": a.get("id")}
        if name == "click":
            return self._point({"op": "double" if a.get("double") else "click", "x": a.get("x"), "y": a.get("y")})
        if name == "right_click":
            return {"op": "right", "id": a["id"]} if a.get("id") is not None else self._point(
                {"op": "right", "x": a.get("x"), "y": a.get("y")})
        if name == "type_text":
            op = {"op": "type", "text": a.get("text", ""), "enter": bool(a.get("enter")),
                  "replace": bool(a.get("replace")), "keys": bool(a.get("keystrokes"))}
            if a.get("id") is not None:
                op["id"] = a["id"]
            return op
        if name == "key":
            return {"op": "key", "combo": a.get("combo", "")}
        if name == "scroll":
            op = {"op": "scroll", "dy": max(-25, min(25, int(a.get("dy", -5))))}
            if a.get("id") is not None:
                op["id"] = a["id"]
            return op
        if name == "open_app":
            return {"op": "open", "app": a.get("name", "")}
        if name == "point_at":
            op = {"op": "mark", "text": str(a.get("text") or "")[:20], "ttl": 7.0}
            if a.get("id") is not None:
                op["id"] = a["id"]
                return op
            return self._point({**op, "x": a.get("x"), "y": a.get("y")})
        if name == "capture_window":
            return {"op": "capture_window", "app": a.get("app", "")}
        return None

    async def _execute(self, calls: list[dict], text: str) -> None:
        answered: set[str] = set()
        try:
            if not calls and self.steps and self.rounds > 0:
                # Mid-task the model sometimes just stops, or says the result
                # instead of calling done: the task is finished, not ignored,
                # and it still gets the result check and the step summary.
                say = EMOJI.sub("", text or "").strip() or "完成了"
                calls = [{"name": "done", "call_id": "", "arguments": json.dumps({"say": say}, ensure_ascii=False)}]
            if not calls:
                self.task_open = False
                # No tool: either not meant for Glide, or a plain answer.
                if text:
                    text = EMOJI.sub("", text).strip()
                    self.log(f"realtime: said {text[:120]!r}")
                    await self.hands.status("done", text, self.steps)
                    asyncio.create_task(self.speak(text))
                else:
                    self.log("realtime: not a command, ignored")
                    await self.hands.status("idle", "常听中")
                return
            finished = None
            changed = False
            for c in calls:
                name = c.get("name", "")
                try:
                    a = json.loads(c.get("arguments") or "{}")
                except ValueError:
                    a = {}
                if name in ("done", "wait", "look", "look_closely"):
                    self.log(f"realtime: {name} {json.dumps(a, ensure_ascii=False)[:100]}")
                if name == "done":
                    finished = str(a.get("say") or text or "完成了")
                    self._output(c["call_id"], "ok")
                    answered.add(c["call_id"])
                    continue
                if name == "wait":
                    await asyncio.sleep(min(3000, int(a.get("ms", 500))) / 1000)
                    self._output(c["call_id"], "ok")
                    answered.add(c["call_id"])
                    continue
                if name == "click_on":
                    t0 = time.perf_counter()
                    xy = await self._locate(str(a.get("what", "")))
                    if not xy:
                        seen = getattr(self, "locate_seen", "")
                        self.log(f"realtime: click_on {a.get('what')!r} -> not found ({seen})")
                        self._output(c["call_id"], "在当前窗口里没找到这个东西" + (f"。现在看到的是：{seen}。"
                                     "如果不在该在的页面，先切到对的页面/标签再找" if seen else ""))
                        answered.add(c["call_id"])
                        break
                    op = {"op": "right" if a.get("right") else "double" if a.get("double") else "click",
                          "x": xy[0], "y": xy[1]}
                    risky = self._risky({**op, "name_hint": a.get("what")})
                    if risky and self.rt.get("confirm_s", 2.5):
                        self.log(f"realtime: pausing before {risky}")
                        await self.hands.status("acting", f"即将{risky} · Esc 取消", self.steps)
                        await asyncio.sleep(float(self.rt.get("confirm_s", 2.5)))
                    await self.hands.status("acting", self.caption() or f"点击 {a.get('what')}", self.steps)
                    if not self.t_first_action:
                        self.t_first_action = time.perf_counter()
                    r = await self.hands.act(op)
                    self.t_last_act = time.perf_counter()
                    ok = r.get("ok")
                    label = f"点击 {str(a.get('what'))[:20]}"
                    self.steps.append(label + ("" if ok else f"（失败：{r.get('error')}）"))
                    self.log(f"realtime: click_on {a.get('what')!r} -> ({xy[0]:.0f},{xy[1]:.0f})pt "
                             f"{'ok' if ok else r.get('error')} (locate {(time.perf_counter() - t0) * 1000:.0f} ms)")
                    self._output(c["call_id"], "已点击" if ok else f"失败：{r.get('error')}")
                    answered.add(c["call_id"])
                    changed = True
                    if not ok:
                        break
                    await asyncio.sleep(0.25)
                    continue
                if name == "look":
                    self.want_image = True
                    self._output(c["call_id"], "下一张屏幕会附截图")
                    answered.add(c["call_id"])
                    continue
                if name == "look_closely":
                    await self.hands.status("thinking", "仔细看屏幕…", self.steps)
                    result = await self._look(str(a.get("question", "")))
                    self._output(c["call_id"], result)
                    answered.add(c["call_id"])
                    continue
                op = self._op(name, a)
                if op and op.get("op") in ("type", "key") and re.search(r"终端|terminal|iterm|命令行|shell|warp|ghostty",
                                                                       self.request or "", re.I):
                    op["terminal_ok"] = True
                sig = json.dumps(op, sort_keys=True, ensure_ascii=False) if op else ""
                # Going round in circles (esc, cmd+k, esc, cmd+k…): this way does not work.
                if op and op.get("op") == "key" and self.recent_ops[-8:].count(sig) >= 3:
                    self.log(f"realtime: blocked a looping {name} {a}")
                    self._output(c["call_id"], "已拦截：你在反复做同样的操作，这条路走不通。不要再试了，"
                                               "根据现在看到的直接 done：做成了就说结果，没做成就如实告诉用户（例如没找到这个人）。")
                    answered.add(c["call_id"])
                    break
                # A third identical action within the last few (shortcuts in
                # between do not count: cmd+l, the same URL, cmd+l, the same URL…).
                if op and op.get("op") not in ("scroll", "key") and self.recent_ops[-6:].count(sig) >= 2:
                    self.log(f"realtime: blocked a third identical {name} {a}")
                    self._output(c["call_id"], "已拦截：同一个操作刚连续做过两次。先看新截图判断它其实已经生效了没有；"
                                               "已经生效就调用 done，没生效就换一种做法（快捷键、别的元素）。")
                    answered.add(c["call_id"])
                    break
                if op is None:
                    self._output(c["call_id"], f"没有工具 {name}")
                    answered.add(c["call_id"])
                    continue
                label = describe(op, self.obs)
                risky = self._risky(op)
                if risky and self.rt.get("confirm_s", 2.5):
                    # Like Skydive: pause before what cannot be undone; Esc or speaking cancels.
                    self.log(f"realtime: pausing before {risky}")
                    await self.hands.status("acting", f"即将{risky} · Esc 取消",
                                            self.steps + [label])
                    await asyncio.sleep(float(self.rt.get("confirm_s", 2.5)))
                await self.hands.status("acting", self.caption() or label, self.steps + [label])
                if not self.t_first_action:
                    self.t_first_action = time.perf_counter()
                    self.log(f"realtime: first action {(self.t_first_action - self.t_stop) * 1000:.0f} ms after speech end")
                r = await self.hands.act(op)
                self.t_last_act = time.perf_counter()
                self.recent_ops = (self.recent_ops + [sig])[-8:]
                ok = r.get("ok")
                self.steps.append(label + ("" if ok else f"（失败：{r.get('error')}）"))
                self.log(f"realtime: {name} {json.dumps(a, ensure_ascii=False)[:120]} [{label}] -> {'ok' if ok else r.get('error')}")
                self._output(c["call_id"], "成功" if ok else f"失败：{r.get('error')}")
                answered.add(c["call_id"])
                changed = True
                if not ok:
                    break
                # Short settle, then the next observation shows the result.
                settle = 0.6 if name == "open_app" else 0.12 if name in ("type_text", "key") else 0.2
                app = (self.obs.get("app") or "").lower()
                if op.get("enter") and any(b in app for b in ("safari", "chrome", "edge", "firefox", "arc", "浏览器")):
                    settle = 1.2  # a page is loading: reading it now shows the old one, half drawn
                await asyncio.sleep(settle)
            for c in calls:
                if c["call_id"] not in answered:
                    self._output(c["call_id"], "前一步失败，没有执行")
                    answered.add(c["call_id"])
            if finished is not None:
                self.task_open = False
                secs = time.perf_counter() - self.t_stop
                self.log(f"realtime: done in {secs:.1f} s after speech end, {self.rounds + 1} round(s): {finished}")
                await self.hands.status("done", finished, self.steps)
                asyncio.create_task(self.speak(finished))
                # Shortcuts alone (cmd+w, cmd+t…) do what they say; checking them
                # only invites false alarms (two tabs with the same title).
                only_keys = all(x.startswith("按 ") for x in self.steps)
                # Nothing happened when every step failed (no such app): nothing to check.
                all_failed = all("失败" in x for x in self.steps)
                if self.steps and not only_keys and not all_failed and self.rt.get("verify", True):
                    asyncio.create_task(self._verify(self.request, list(self.steps), finished, self.turn))
                return
            self.rounds += 1
            if self.rounds >= int(self.rt.get("max_rounds", 12)):
                await self.hands.status("error", "步数用完，没有完成", self.steps)
                return
            if changed or self.want_image:
                await self._observe(after_action=True)
            self._ask()
        except asyncio.CancelledError:
            for c in calls:
                if c["call_id"] not in answered:
                    self._output(c["call_id"], "被用户打断，没有执行")
            raise
        except Exception as exc:  # noqa: BLE001 - never leave a task hanging silently
            import traceback
            self.log("realtime: execute crashed: " + "".join(traceback.format_exception(exc))[-800:])
            for c in calls:
                if c["call_id"] not in answered:
                    self._output(c["call_id"], f"出错：{exc}"[:200])
            await self.hands.status("error", f"出错了：{exc}"[:80], self.steps)

    SEND_APPS = ("飞书", "lark", "feishu", "微信", "wechat", "企业微信", "钉钉", "邮件", "mail", "信息", "messages",
                 "slack", "outlook", "qq")

    def _risky(self, op: dict) -> str | None:
        """What an action would do that cannot be taken back, if anything."""
        app = (self.obs.get("app") or "").lower()
        if any(t in app for t in ("终端", "terminal", "iterm", "warp", "ghostty", "kitty", "alacritty", "hyper")):
            if op.get("op") == "type" and op.get("enter"):
                t = op.get("text", "")
                return f"在{self.obs.get('app')}里执行「{t[:16]}{'…' if len(t) > 16 else ''}」"
            if op.get("op") == "key" and op.get("combo", "").lower() in ("return", "enter"):
                return f"在{self.obs.get('app')}里执行命令"
        if op.get("op") == "type" and op.get("enter") and any(a in app for a in self.SEND_APPS):
            t = op.get("text", "")
            return f"发送「{t[:12]}{'…' if len(t) > 12 else ''}」"
        if op.get("op") in ("press", "click") and (op.get("id") is not None or op.get("name_hint")):
            name = op.get("name_hint") or next(
                (e.get("name") or "" for e in self.obs.get("elements", []) if e["id"] == op["id"]), "")
            for word, what in (("发送", "发送"), ("Send", "发送"), ("删除", "删除"), ("Delete", "删除"),
                               ("永久", "永久删除"), ("支付", "支付"), ("付款", "付款"), ("购买", "购买")):
                if word in name and (len(name) <= 12 or op.get("name_hint")):
                    return f"点击「{name}」（{what}）"
        if op.get("op") == "key" and op.get("combo", "").lower() in ("return", "enter", "cmd+return", "cmd+enter") \
                and any(a in app for a in self.SEND_APPS) and self.steps and \
                ("输入" in self.steps[-1] or "cmd+v" in self.steps[-1]):
            return "发送刚输入的内容"
        return None

    async def _verify(self, request: str, steps: list[str], claim: str, turn: int) -> None:
        """Slow check after a task with real actions: does the screen agree with
        what Glide told the user? If not, correct the message (no more actions)."""
        await asyncio.sleep(0.8)  # let the app finish drawing (WeChat paints a chat late)
        try:
            obs = await self.hands.observe(screenshot=True)
            shot = obs.get("screenshot")
            if not shot or turn != self.turn:
                return
            prompt = (f"用户的要求：{request}\n动作前最前面的 App：{getattr(self, 'before', '-')}\n"
                      f"助手做了：{'；'.join(steps)}\n助手告诉用户：{claim}\n"
                      f"现在最前面的 App：{obs.get('app')}，窗口：{obs.get('window') or '-'}（截图是整个屏幕，后面可能露出别的 App；屏幕上方深色的“LumaDive”悬浮条和 Glide 输入条是常驻的工具条，与任务无关，忽略）。\n"
                      "判断助手的结论是否被截图明确推翻：只看用户要求的核心结果（做成了/没做成、答案数值），忽略空格、标点、措辞；"
                      "只按要求本身判断（例如关掉一个标签页不要求窗口消失；关掉标签页/窗口后显示的是另一个标签页或后面别的窗口是正常的，只看被关的那个（动作前的那个）是否还在；打开聊天不要求有新消息；但打开某人/某群的聊天，聊天标题必须是这个人/群，打开的是 AI 助手、AI 对话（豆包工作、“AI 生成可能有误”）或别的会话就是没做成，哪怕 AI 对话的标题同名）。"
                      "只有截图清楚显示结果和结论相反时才 agree=false；看不到、看不清或无法判断时一律 agree=true。"
                      "先看清再判断。只回复 JSON：{\"seen\": \"截图里和要求相关的关键事实（如聊天窗口顶部的会话名、输入框内容、显示的结果）\", "
                      "\"agree\": true/false, \"say\": \"agree=false 时，一句话说清实际结果\"}")
            # The stronger vision model: this runs after the reply, so its extra
            # second costs nothing, and a wrong "更正" is worse than none.
            checker = self.vision if self.rt.get("verify_strong", True) else self.checker
            r = await checker.json([{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}}]}], max_tokens=200)
        except Exception as exc:  # noqa: BLE001 - a check is a bonus
            self.log(f"realtime: verify failed: {exc}")
            return
        self.log(f"realtime: verify {json.dumps(r, ensure_ascii=False)[:200]} ({checker.last_ms:.0f} ms)")
        if r.get("agree") is False and r.get("say") and turn == self.turn:
            say = str(r["say"])[:120]
            self.outbox.put_nowait(_ev("conversation.item.create", item={
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": f"（核查：{say}）"}]}))
            await self.hands.status("done", "更正：" + say, steps)
            if self.rt.get("speak", True) and turn == self.turn:
                short = say.split("。")[0]
                asyncio.create_task(self.speak("更正：" + short if len(short) <= 34 else "更正一下，刚才的结果不对，详情看浮窗。"))

    async def _locate(self, what: str) -> tuple[float, float] | None:
        """Ground a description to screen points with the fast vision model.

        The display screenshot shows other apps behind the front window, and
        the locator happily picks their look-alike controls (Feishu's search
        icon when asked for WeChat's). So it gets only the front window's
        rectangle, captured fresh and sharper; the whole display only when
        the window is unknown."""
        self.locate_seen = ""
        if not what:
            return None
        s = None
        f = self.obs.get("frame") or []
        if len(f) == 4 and f[2] > 80 and f[3] > 60:
            try:
                r = await self.hands.call("/screenshot", {"rect": [f[0] - 4, f[1] - 4, f[2] + 8, f[3] + 8]})
                if r.get("image"):
                    s = r
            except Exception as exc:  # noqa: BLE001
                self.log(f"realtime: window shot failed: {exc}")
        s = s or self.shot
        if not s:
            return None
        try:
            r = await self.checker.json([{"role": "user", "content": [
                {"type": "text", "text": f"这张截图是 {s['width']}x{s['height']} 像素。找到：{what}。必须确实是这个东西，不要用相近的别的控件代替。"
                 "只回复 JSON：{\"found\": true/false, \"x\": 中心点横坐标, \"y\": 中心点纵坐标}（截图像素）。"
                 "找不到时 {\"found\": false, \"seen\": \"一句话：现在是什么界面、有哪些主要按钮/入口\"}。"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s["image"]}}]}], max_tokens=80)
        except Exception as exc:  # noqa: BLE001
            # The model sometimes writes almost-JSON ({"x": 498, y: 225}).
            m = re.search(r"found\W*(true|false).*?x\W*(\d+).*?y\W*(\d+)", str(exc), re.S)
            if not m:
                self.log(f"realtime: locate failed: {exc}")
                return None
            r = {"found": m.group(1) == "true", "x": m.group(2), "y": m.group(3)}
        if not r.get("found"):
            self.locate_seen = str(r.get("seen") or "")[:120]
            return None
        try:
            x, y = int(float(r["x"])), int(float(r["y"]))
        except (KeyError, TypeError, ValueError):
            return None
        if not (0 <= x < s["width"] and 0 <= y < s["height"]):
            return None
        k = s["pt_per_px"]
        return s["origin_x"] + x * k, s["origin_y"] + y * k

    async def _look(self, question: str) -> str:
        s = None
        try:  # a fresh look: the last observation may show a page still loading
            r = await asyncio.wait_for(self.hands.call("/screenshot"), 4)
            if r.get("image"):
                s = r
        except Exception:  # noqa: BLE001
            pass
        s = s or self.shot
        if not s:
            return "没有截图"
        try:
            r = await self.vision.json([{"role": "user", "content": [
                {"type": "text", "text": f"看这张屏幕截图回答，只回复 JSON：{{\"answer\": \"…\"}}。问题：{question}"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s["image"]}}]}], max_tokens=400)
            return str(r.get("answer", ""))[:800]
        except Exception as exc:  # noqa: BLE001
            return f"看图失败：{exc}"[:200]
