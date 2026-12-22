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

INSTRUCTIONS = """你是 Glide，替用户操作这台 Mac 的通用助手。任何 App、任何界面、任何任务你都能像熟练的人一样完成：打开和切换 App、点击、输入、快捷键、滚动、拖动、在画布上画画和手写、读屏幕回答问题、在 App 之间搬运内容、上网查资料……没见过的界面也一样：看屏幕，判断，动手，看结果，再调整。麦克风一直开着。
对话里会不断给你屏幕（带编号的截图，以及最前面 App 的界面元素清单：编号、角色、名称、截图像素坐标）。截图里能看到鼠标指针；红色十字是你上一个点击/拖动的落点，用它核对上一步点没点准。旧屏幕只用来回顾，操作一律以编号最大的最新屏幕为准，元素编号也只用最新屏幕里的。

怎么做事：
- 用户让你做事：直接调用工具，调用前不要输出任何文字，也不要问“要不要”。一次可以调用多个互不影响的工具。
- 每次工具执行完，你会收到结果和新的屏幕，再决定下一步。结果确定的连续动作放进同一次回复一口气做完；结果不确定的（界面会变、要找目标、要读内容）做完这一步就停下看新屏幕。
- 全部做完调用 done：say 用一句不超过 20 个字的中文说结果；用户问的是内容（查资料、读页面、问数值）时，say 直接给出答案本身，可以 2–4 句，不要只说“已查到”。
- 涉及多个 App 的任务按顺序做：先在第一个 App 里拿到需要的内容（读到的文字记在你的上下文里），再去下一个 App，不要来回切换。

看和点：
1. 元素清单里有的东西用 press 按编号点，最准；清单里没有的（画布、图片、自绘的界面、弹出的菜单）用 click_on 按描述点；坐标很明确时才用 click。不要编造编号。
2. 每个动作做完先看新截图判断有没有生效，再决定下一步。没生效就换一种做法，不要重复同一个动作；很多按钮是开关，再点一次会撤销刚才的效果。
3. 要在某个列表或页面里找东西，先确认屏幕上就是那个列表或页面，不是就先切过去；找不到再搜索。在搜索框里输入要找的名字后不要按回车（回车可能触发别的功能），看搜索结果，点名字对得上的那一项。搜不到，或打开后发现不是要找的那个，就退回（esc）并如实告诉用户，绝不随便打开一个相近的。
4. 打开某个人、群、文档之后，核对标题确实是要找的那个再继续。人名可能是同音字，以屏幕上读音相近的为准。
5. 截图里的细节看不清时用 look_closely。

输入：
6. 能用键盘完成的优先用键盘：快捷键、type_text（不接受粘贴的地方用 keystrokes=true 逐键输入）。用户说“新建”就一定新建，绝不改写已有内容；只有用户明确要改刚才那段才用 replace。写作类要求（润色、加长）由你写出完整文字再替换原文。
7. 会发送、提交、删除、付款等无法撤回的动作，把 irreversible 设为 true（会先停 2.5 秒让用户取消）；做之前确认对象和内容都对。
8. 键盘输入只会进入最前面的 App：要在哪个 App 里输入，先确认它在最前面，不在就 open_app。

画画和拖动：
9. 画画、手写、签名：在画布上真的画（用 draw，或交给 precise），不要用文字或字符画代替。
10. 拖文件、拖滑块、移动东西：用 drag。
11. 需要看着画面精确定位的连续操作（画画、手写、按图形对齐），以及同一步你连续两次没做成：调用 precise 交给更强的看图模型。普通的界面操作（点按钮、菜单、输入、快捷键、整理列表）自己做，它更慢。

网页：
12. 新开标签页 cmd+t，地址栏 cmd+l，关掉当前标签页 cmd+w（只在用户要求时）。查资料不要猜具体页面的网址：用户点名了网站就去它的首页用站内搜索，否则在地址栏直接输入关键词搜索，读结果页，摘要里有答案就直接回答。

教用户：
13. 用户问“在哪里/怎么做/圈出来/指给我看”：用 point_at 在屏幕上圈出来并配说明，自己不点。相关 App 不在最前面就先 open_app，等新屏幕再圈。教多步操作只圈第一步，done 的 say 里说清后续步骤。

对话：
- 你的回复会被朗读出来，麦克风可能录到一部分：听到和你上一句相同或相近的话，那是你自己的声音，什么都不做。
- 回复用纯文字，不要表情符号。用户只是附和（嗯、好的、谢谢），或者不是在对你说话（和别人聊天、自言自语、只说了半句）：不调用工具，也不回复。
- 用户在你做事时说“停/算了/别做了”：调用 done，say 为“已停止”。“关掉 X”是让你去关那个东西，不是让你停下。说“不对，改成…/撤回/再长一点”：结合刚才做过的事继续操作。
- 不要退出 App、关闭窗口、删除文件，除非用户明确要求。"""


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
    _tool("press", "点击/按下元素清单里编号为 id 的元素", {"id": _INT, "irreversible": _BOOL}, ["id"]),
    _tool("click", "点击截图上的像素坐标（清单里没有的东西才用）；double=true 双击",
          {"x": _INT, "y": _INT, "double": _BOOL, "irreversible": _BOOL}, ["x", "y"]),
    _tool("right_click", "右键点击：给 id，或给截图坐标 x,y", {"id": _INT, "x": _INT, "y": _INT}, []),
    _tool("type_text", "输入文字。给 id 会先点进那个输入框；enter=true 输入后回车；replace=true 先清空原内容；"
          "keystrokes=true 用逐个按键代替粘贴（不接受粘贴的地方，只限英文数字符号）；"
          "这次回车会发送或提交时 irreversible=true",
          {"text": _STR, "id": _INT, "enter": _BOOL, "replace": _BOOL, "keystrokes": _BOOL, "irreversible": _BOOL}, ["text"]),
    _tool("key", "快捷键，例如 cmd+n、cmd+f、return、esc、cmd+z。只作用于最前面的 App：要用的 App 不在最前面时，先 open_app 再按；"
          "这次按键会发送、提交或删除时 irreversible=true", {"combo": _STR, "irreversible": _BOOL}, ["combo"]),
    _tool("scroll", "滚动，dy 是行数（-5 约半屏向下，正数向上，范围 -25..25）。可给 id 指定在哪个元素上滚动", {"dy": _INT, "id": _INT}, ["dy"]),
    _tool("open_app", "打开或切换到某个 App（用它在程序坞/启动台里显示的名字）", {"name": _STR}, ["name"]),
    _tool("wait", "等界面加载，毫秒", {"ms": _INT}, ["ms"]),
    _tool("capture_window", "把某个 App 的窗口截图复制到剪贴板，之后可以 cmd+v 粘贴发送", {"app": _STR}, ["app"]),
    _tool("point_at", "在屏幕上画圈标出某个东西并配一句说明，不点击。用于“圈出/指给我看/在哪里/教我怎么做”；"
          "给 id（清单元素）或截图坐标 x,y；text 是不超过 12 个字的说明",
          {"id": _INT, "x": _INT, "y": _INT, "text": _STR}, []),
    _tool("click_on", "按描述点击：清单里没有这个东西、你又不确定它的准确坐标时用（自绘界面、画布、图片、弹出菜单里的东西）。"
          "what 写清楚是屏幕上哪个东西和它在哪，如“左侧搜索结果里名为张三的那一项”；right=true 右键，double=true 双击",
          {"what": _STR, "right": _BOOL, "double": _BOOL, "irreversible": _BOOL}, ["what"]),
    _tool("draw", "在画布上用鼠标画（按住拖动），像人画画一样每次只画一个部件（1–3 笔），画完会给你新截图，"
          "再对着已经画出来的部分决定下一笔的位置。坐标都是最新截图的像素："
          "{\"ellipse\": [cx, cy, rx, ry]} 画椭圆/圆，加 \"arc\": [起始角, 结束角]（度，0 在右、90 在下、180 在左、270 在上）只画一段弧；"
          "{\"points\": [[x, y], …]} 画折线/曲线（点密一些就是平滑曲线），\"closed\": true 首尾相连。"
          "笔画必须整个落在画布空白处，不能碰到工具条或窗口外",
          {"strokes": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {
               "ellipse": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
               "arc": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
               "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
               "closed": _BOOL}}},
           "part": _STR}, ["strokes"]),
    _tool("drag", "按住鼠标从一处拖到另一处（拖文件、拖滑块、拖动窗口里的东西）。起点/终点用元素编号 from_id/to_id，"
          "或截图像素坐标 from_x,from_y / to_x,to_y",
          {"from_id": _INT, "to_id": _INT, "from_x": _INT, "from_y": _INT, "to_x": _INT, "to_y": _INT}, []),
    _tool("precise", "交给更强（也更慢）的看图模型去做一段需要看着画面精确定位的操作：画画、手写、按图形位置对齐、拖到准确位置，"
          "或者同一步你已经连续两次没做成。普通的点按钮、打开菜单、输入、快捷键你自己做，不要交给它。"
          "它会自己一步步看屏幕、操作，做完把结果告诉你。goal 写清楚这一段要达成什么",
          {"goal": _STR}, ["goal"]),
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
        self.precise = LLM(cfg.get("precise") or cfg["vision"])  # drives _slow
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
        self.installed: list[str] = []  # app names on this Mac, for "打开X" without the model
        self.work_pid = 0  # the app the task is working in: keys and typing go there only
        self.own_pid = 0
        self.last_point: list[float] | None = None  # where the last pointer action landed (screen points)
        self.fails = 0  # things that did not work in this task; at 3 the strong model takes over
        self.escalated = False
        self.last_press = ""  # name of the button pressed by the last action
        self.toggle_warned = ""
        self.t_task = 0.0  # when the current request was made
        self.user_quiet_at = 0.0  # carry on once the user has left mouse and keyboard alone until then
        self.yielding = False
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
                    if not self.installed:
                        asyncio.create_task(self._load_apps())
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

    SLOW_PROMPT = """你在替用户操作一台 Mac，负责一段需要看着画面精确操作的工作。每次只决定一个动作，执行后会给你新截图，再决定下一个。
截图里能看到鼠标指针，红色十字是上一个动作的落点。坐标一律用截图像素。
只回复一个 JSON：{"thought": "一句话：现在看到什么、下一步为什么", "action": {...}}，action 是下面之一：
{"type": "click", "x": 0, "y": 0}（可加 "double": true 或 "right": true）
{"type": "drag", "path": [[x, y], [x, y], …]}（按住从第一个点经过各点拖到最后一个点再松开：拖东西、画任意曲线；点越密越平滑）
{"type": "draw", "strokes": [{"ellipse": [cx, cy, rx, ry], "arc": [起始角, 结束角]}, {"points": [[x, y], …], "closed": false}]}（最多 3 笔，画椭圆、弧线、折线）
{"type": "type", "text": "…", "enter": false}
{"type": "key", "combo": "cmd+z"}
{"type": "scroll", "x": 0, "y": 0, "dy": -5}
{"type": "done", "say": "一句话说做成了什么"}
{"type": "fail", "say": "一句话说为什么做不成"}
做事像熟练的人：先确认在对的地方、工具状态对，再动手；每一步都对着截图里已有的东西定位；做完看整体是否达到目标，满意再 done。不要退出 App、关闭窗口、删除文件。"""

    async def _slow(self, goal: str, turn0: int, max_steps: int = 16) -> str:
        """The strong vision model drives for a while: one action per look."""
        history: list[str] = []
        seen: list[str] = []  # actions so far, to catch going back and forth
        model = self.precise.spec["model"]
        await self.hands.status("thinking", f"交给 {model} 仔细做…", self.steps)
        for _ in range(max_steps):
            if self.turn != turn0:
                return "被用户打断了"
            obs = await self._observe_safely()
            shot = obs.get("screenshot")
            # The strong model works on the front window at full sharpness, not
            # the downscaled display: small parts and thin lines stay visible.
            f = obs.get("frame") or []
            if len(f) == 4 and f[2] > 200 and f[3] > 150:
                try:
                    r = await asyncio.wait_for(self.hands.call("/screenshot", {
                        "rect": [f[0] - 4, f[1] - 4, f[2] + 8, f[3] + 8], "max_width": 1600,
                        **({"mark": self.last_point} if self.last_point else {})}), 4)
                    if r.get("image"):
                        shot = r
                except Exception:  # noqa: BLE001
                    pass
            if not shot:
                return "拿不到截图，没做"
            obs["screenshot"] = shot
            self.obs, self.shot = obs, shot
            text = (f"用户的要求：{self.request}\n这一段的目标：{goal}\n已经做了：{'；'.join(self.steps[-12:] + history[-8:]) or '还没有'}\n"
                    f"当前屏幕（截图 {shot['width']}x{shot['height']} 像素）：\n" + fmt_obs(obs, shot, limit_chars=2500))
            try:
                r = await asyncio.wait_for(self.precise.json([{"role": "system", "content": self.SLOW_PROMPT}, {"role": "user", "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}}]}], max_tokens=1500), 40)
            except Exception as exc:  # noqa: BLE001
                why = "40 秒没有响应" if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) else str(exc)[:80]
                self.log(f"realtime: slow step failed: {why}")
                return f"强模型出错：{why}"
            if self.turn != turn0:
                return "被用户打断了"
            act = r.get("action") or {}
            kind = act.get("type")
            self.log(f"realtime: slow ({self.precise.last_ms:.0f} ms) {str(r.get('thought'))[:80]!r} -> {json.dumps(act, ensure_ascii=False)[:160]}")
            if kind in ("done", "fail"):
                return ("做完了：" if kind == "done" else "没做成：") + str(act.get("say") or "")
            sig = json.dumps(act, sort_keys=True, ensure_ascii=False)
            if seen[-4:].count(sig) >= 2:
                self.log("realtime: slow step repeats itself, refused")
                history.append(f"没执行：这个动作（{kind} {act.get('combo') or ''}）最近已经做过两次，"
                               "说明在来回切换或没生效；先根据截图确认现在的状态，换一种做法，做不到就 fail")
                seen.append(sig)
                continue
            seen.append(sig)
            result = await self._slow_act(act)
            history.append(result)
            await self.hands.status("acting", result, self.steps)
        return "步数用完了：" + "；".join(history[-3:])

    async def _slow_act(self, act: dict) -> str:
        kind = act.get("type")
        if kind == "draw":
            paths, why = self._strokes({"strokes": act.get("strokes") or []})
            if not paths:
                return "没画：" + why
            blank = False
            for path in paths:
                r = await self.hands.act({"op": "drag", "path": path, "check": True})
                self.last_point = path[-1]
                blank = blank or r.get("marked") is False
            self.steps.append(f"画 {len(paths)} 笔" + ("（没留下痕迹）" if blank else ""))
            return f"画了 {len(paths)} 笔" + ("，但屏幕上没有留下痕迹（这里现在不能画）" if blank else "")
        if kind == "drag":
            pts = [self._point({"x": p[0], "y": p[1]}) for p in act.get("path") or [] if len(p) >= 2]
            if len(pts) < 2:
                return "拖动参数不对"
            r = await self.hands.act({"op": "drag", "path": [[p["x"], p["y"]] for p in pts]})
            self.last_point = [pts[-1]["x"], pts[-1]["y"]]
            self.steps.append("拖动")
            return "拖动" + ("" if r.get("ok") else f"失败：{r.get('error')}")
        if kind == "click":
            op = self._point({"op": "right" if act.get("right") else "double" if act.get("double") else "click",
                              "x": act.get("x"), "y": act.get("y")})
        elif kind == "type":
            op = {"op": "type", "text": str(act.get("text") or ""), "enter": bool(act.get("enter"))}
        elif kind == "key":
            op = {"op": "key", "combo": str(act.get("combo") or "")}
        elif kind == "scroll":
            p = self._point({"x": act.get("x"), "y": act.get("y")}) if act.get("x") is not None else {}
            op = {"op": "scroll", "dy": max(-25, min(25, int(act.get("dy") or -5))), **({"x": p["x"], "y": p["y"]} if p else {})}
        else:
            return f"不认识的动作 {kind}"
        if op["op"] in ("type", "key") and self.work_pid:
            op["expect_pid"] = self.work_pid
        risky = self._risky(op)
        if risky:
            await self.hands.status("acting", f"即将{risky} · Esc 取消", self.steps)
            await asyncio.sleep(float(self.rt.get("confirm_s", 2.5)))
        r = await self.hands.act(op)
        self.last_point = self._landing(op)
        label = describe(op, self.obs)
        self.steps.append(label + ("" if r.get("ok") else f"（失败：{r.get('error')}）"))
        if r.get("ok") and op["op"] in ("click", "double", "right"):
            await self._follow_front()
        await self._settle(1.5)  # a window going full screen takes most of a second to finish
        return label + ("" if r.get("ok") else f"失败：{r.get('error')}")

    async def _frame_sig(self) -> int | None:
        try:
            return (await asyncio.wait_for(self.hands.call("/frame_sig"), 2.5)).get("sig")
        except Exception:  # noqa: BLE001
            return None

    async def _settle(self, max_s: float) -> None:
        """Wait until the screen stops changing (two equal fingerprints), at most max_s."""
        t0 = time.perf_counter()
        await asyncio.sleep(0.08)
        prev = None
        while time.perf_counter() - t0 < max_s:
            sig = await self._frame_sig()
            if sig is None:
                await asyncio.sleep(max(0.0, 0.3 - (time.perf_counter() - t0)))
                return
            if sig == prev:
                return
            prev = sig
            await asyncio.sleep(0.06)

    async def _screen_changed(self, sig0: int | None) -> bool:
        if sig0 is None:
            return False
        await asyncio.sleep(0.15)  # let the change paint
        sig = await self._frame_sig()
        return sig is not None and sig != sig0

    def _landing(self, op: dict) -> list[float] | None:
        """Where a pointer action landed, in screen points (for the red cross on the next screenshot)."""
        if op.get("op") == "drag" and op.get("path"):
            return op["path"][-1]
        if op.get("op") in ("click", "double", "right", "press", "scroll", "type") :
            if op.get("x") is not None and op.get("y") is not None:
                return [float(op["x"]), float(op["y"])]
            if op.get("id") is not None:
                e = next((e for e in self.obs.get("elements", []) if e.get("id") == op["id"]), None)
                if e:
                    return [float(e["x"]), float(e["y"])]
        return self.last_point

    async def _follow_front(self) -> None:
        """The app in front after a deliberate action is where the task now works."""
        try:
            r = await asyncio.wait_for(self.hands.call("/front"), 2)
            if r.get("pid") and r.get("pid") != self.own_pid:
                self.work_pid = int(r["pid"])
        except Exception:  # noqa: BLE001
            pass

    async def _load_apps(self) -> None:
        """Names of the apps on this Mac (localized, as the Dock shows them)."""
        try:
            r = await asyncio.wait_for(self.hands.call("/apps"), 10)
            self.installed = [n for n in r.get("apps") or [] if n]
            self.own_pid = int(r.get("own_pid") or 0)
            self.log(f"realtime: {len(self.installed)} apps installed")
            if self.lexicon:
                self.lexicon.set_apps(self.installed)
        except Exception as exc:  # noqa: BLE001
            self.log(f"realtime: could not list apps: {exc}")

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

    def user_input(self, kind: str) -> None:
        """The user touched the mouse or keyboard while Glide was acting. Like
        Skydive: let go at once, drop what was queued, wait until the user is
        done, then look at the screen again and carry on. Only a long stretch
        of the user's own work pauses the task for good."""
        if not self.task_open or not self.t_first_action:
            return  # nothing to yield yet: the user still owns the screen while the model thinks
        if time.perf_counter() - self.t_task < 1.5:
            return
        now = time.perf_counter()
        self.user_quiet_at = now + (3.0 if kind == "key" else 1.5)  # typing pauses between keys
        if self.yielding:
            return
        self.yielding = True
        self.log(f"realtime: user input ({kind}), yielding")
        self.turn += 1
        self.interrupt()
        asyncio.create_task(self.hands.status("listening", "你在操作，我先让开 · 停手后接着做", self.steps))
        asyncio.create_task(self._resume_after_user(self.turn, now))

    async def _resume_after_user(self, turn: int, since: float) -> None:
        try:
            while time.perf_counter() < self.user_quiet_at:
                if self.turn != turn:  # a new request or a stop: nothing to resume
                    self.log("realtime: not resuming, a new turn started meanwhile")
                    return
                if time.perf_counter() - since > 20:
                    self.task_open = False
                    self.log("realtime: the user kept working, task paused")
                    await self.hands.status("stopped", "你在操作，任务先暂停 · 说“继续”接着做", self.steps)
                    self.outbox.put_nowait(_ev("conversation.item.create", item={
                        "type": "message", "role": "user", "content": [{"type": "input_text", "text":
                            "（用户自己操作了一会儿，Glide 暂停了。用户说“继续”时，看最新屏幕接着做没做完的部分。）"}]}))
                    return
                await asyncio.sleep(0.2)
            if self.turn != turn or not self.task_open:
                self.log(f"realtime: not resuming (turn changed: {self.turn != turn}, task open: {self.task_open})")
                return
            self.log("realtime: user is done, carrying on")
            await self.hands.status("thinking", "接着做…", self.steps)
            self.outbox.put_nowait(_ev("conversation.item.create", item={
                "type": "message", "role": "user", "content": [{"type": "input_text", "text":
                    "（用户刚才动了鼠标或键盘，Glide 让开了一下，没执行完的动作已丢弃。看最新屏幕，接着把任务做完。）"}]}))
            await self._observe(after_action=True)
            await self._ask_when_free()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never leave a task hanging silently
            self.log(f"realtime: resume failed: {type(exc).__name__}: {exc}")
            await self.hands.status("error", "恢复失败，请再说一次", self.steps)
        finally:
            self.yielding = False

    async def reset(self) -> None:
        """Start over: stop whatever runs, forget the conversation, new session."""
        self.log("realtime: reset requested, starting a fresh session")
        self.turn += 1
        self.interrupt()
        self.task_open = False
        self.steps, self.request, self.rounds = [], "", 0
        self.items, self.obs_kept, self.obs_item = [], [], None
        self.yielding, self.t_first_action = False, 0.0
        if self.ws is not None:
            await self.ws.close()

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
        names = set(self.installed) | set(self.obs.get("apps") or [])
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
        self.last_press, self.toggle_warned = "", ""
        self.work_pid, self.last_point = 0, None
        self.fails, self.escalated = 0, False
        await self._follow_front()  # the user asked while looking at this app
        self.before = f"{self.obs.get('app') or '-'}，窗口：{self.obs.get('window') or '-'}"
        self.t_stop = t
        self.request = text
        self.task_open = True
        self.t_task = time.perf_counter()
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

    def _delete(self, iid: str) -> None:
        """Delete a conversation item and forget it at once (a later trim must not delete it twice)."""
        self.outbox.put_nowait(_ev("conversation.item.delete", item_id=iid))
        self.items = [(i, t) for i, t in self.items if i != iid]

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
            self._delete(i)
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
            self.t_task = time.perf_counter()
            self.before = f"{self.obs.get('app') or '-'}，窗口：{self.obs.get('window') or '-'}"
            self.rounds = 0
            self.steps = [x for x in self.steps if x.endswith("（边听边做）")] if self.early_opened else []
            self.recent_ops = []
            self.last_press, self.toggle_warned = "", ""
            self.work_pid, self.last_point = int(self.obs.get("pid") or 0), None
            self.fails, self.escalated = 0, False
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
            ours = self.retry_turn == self.turn and self.asked_turn == self.turn - 1  # our watchdog gave up on it
            if ours and r.get("status") == "completed":
                # It arrived just after the timeout: use it instead of asking again.
                self.log("realtime: the slow response arrived after all, using it")
                self.retry_turn = -1
                self.asked_turn = self.turn
            if r.get("status") != "completed" or self.asked_turn != self.turn:
                if calls:  # every call needs an answer before the model is asked again
                    why = ("响应太慢被系统取消了，没有执行（不是用户打断）；看最新屏幕重新发出这一步" if ours
                           else "被用户打断，没有执行")
                    for c in calls:
                        self._output(c["call_id"], why)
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
        if after_action and self.rt.get("text_first", False) and not self.want_image:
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
            return await asyncio.wait_for(self.hands.observe(screenshot=True, mark=self.last_point or None,
                                                             ax_ms=int(self.rt.get("ax_ms", 1200))), 8)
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
            # The gateway ends a session after 60 minutes, mid-task if it must:
            # start a fresh one while nothing is going on.
            if self.ws is not None and not busy and not self.task_open and not self.speaking \
                    and time.perf_counter() - self.t_connected > float(self.rt.get("session_s", 3300)):
                self.log("realtime: renewing the session before its 60-minute limit")
                asyncio.create_task(self.ws.close())
                continue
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
            self._delete(self.obs_item)
        elif self.obs_item:
            self.obs_kept.append(self.obs_item)
            if len(self.obs_kept) > int(self.rt.get("keep_screens", 3)):
                for old in self.obs_kept[:-1]:
                    self._delete(old)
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
            await asyncio.sleep(float(self.rt.get("response_timeout_s", 10)))
            if self.ask_n == n and self.turn == turn and self.done_n < n:
                self.log(f"realtime: response took over {self.rt.get('response_timeout_s', 10)} s, retrying")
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
        if name == "drag":
            def end(which: str) -> list[float] | None:
                i = a.get(f"{which}_id")
                if i is not None:
                    e = next((e for e in self.obs.get("elements", []) if e.get("id") == i), None)
                    return [e["x"], e["y"]] if e else None
                if a.get(f"{which}_x") is not None and a.get(f"{which}_y") is not None:
                    p = self._point({"x": a[f"{which}_x"], "y": a[f"{which}_y"]})
                    return [p["x"], p["y"]]
                return None
            p0, p1 = end("from"), end("to")
            if not p0 or not p1:
                return None
            mid = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2]
            return {"op": "drag", "path": [p0, mid, p1], "step_us": 6000, "what": "drag"}
        return None

    def _strokes(self, a: dict) -> tuple[list[list[list[float]]], str]:
        """draw arguments (screenshot pixels) -> one screen-point path per
        stroke, or why not. A stroke that leaves the front window (minus its
        title bar and the bottom tool strip) is refused, not squeezed in: a
        drag on whatever is behind moves things, and a clipped shape is wrong."""
        import math
        s = self.shot or {}
        if not s.get("pt_per_px"):
            return [], "还没有截图"
        k = s["pt_per_px"]
        f = self.obs.get("frame") or []
        safe = None
        if len(f) == 4:
            safe = ((f[0] - s["origin_x"]) / k + 8, (f[1] - s["origin_y"]) / k + 50,
                    (f[0] + f[2] - s["origin_x"]) / k - 8, (f[1] + f[3] - s["origin_y"]) / k - 55)
        paths = []
        for n, st in enumerate((a.get("strokes") or [])[:3], 1):
            try:
                if st.get("ellipse"):
                    cx, cy, rx, ry = (float(v) for v in st["ellipse"][:4])
                    a0, a1 = (float(v) for v in (st.get("arc") or [0, 360])[:2])
                    if a1 <= a0:
                        a1 += 360
                    m = max(12, int((a1 - a0) / 6))
                    px = [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / m)),
                           cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / m))) for i in range(m + 1)]
                elif st.get("points"):
                    px = [(float(p[0]), float(p[1])) for p in st["points"] if isinstance(p, (list, tuple)) and len(p) >= 2]
                    if st.get("closed") and len(px) > 2:
                        px.append(px[0])
                else:
                    continue
            except (TypeError, ValueError):
                return [], f"第 {n} 笔参数不对"
            if len(px) < 2:
                continue
            if safe and not all(safe[0] <= x <= safe[2] and safe[1] <= y <= safe[3] for x, y in px):
                return [], (f"第 {n} 笔超出了画布（最前面窗口的可画范围约 x {safe[0]:.0f}~{safe[2]:.0f}、"
                            f"y {safe[1]:.0f}~{safe[3]:.0f}，还要避开工具条），这次一笔都没画，缩小或移动后再画")
            paths.append([[round(s["origin_x"] + x * k, 1), round(s["origin_y"] + y * k, 1)] for x, y in px])
        return paths, "" if paths else "没有可画的笔画"

    async def _execute(self, calls: list[dict], text: str) -> None:
        answered: set[str] = set()
        turn0 = self.turn
        # Fingerprint of the screen this reply was based on, if it has several
        # actions (the first one may change what the others point at).
        n_acts = sum(1 for c in calls if c.get("name") not in ("done", "wait", "look", "look_closely"))
        sig0 = await self._frame_sig() if n_acts > 1 else None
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
                if name == "draw":
                    paths, why = self._strokes(a)
                    if not paths:
                        self.log(f"realtime: draw refused: {why}")
                        self.fails += 1
                        self._output(c["call_id"], "没画：" + why)
                        answered.add(c["call_id"])
                        break
                    label = f"画{a.get('part') or ''} {len(paths)} 笔".replace("画 ", "画 ", 1)
                    await self.hands.status("acting", self.caption() or label, self.steps + [label])
                    if not self.t_first_action:
                        self.t_first_action = time.perf_counter()
                    bad = 0
                    blank = False
                    for path in paths:
                        if self.turn != turn0:  # the user spoke or pressed Esc: stop mid-drawing
                            break
                        r = await self.hands.act({"op": "drag", "path": path, "check": True})
                        self.last_point = path[-1]
                        bad += 0 if r.get("ok") else 1
                        if r.get("marked") is False:  # nothing appeared: not on a canvas
                            blank = True
                            break
                    self.t_last_act = time.perf_counter()
                    self.steps.append(label + (f"（{bad} 笔失败）" if bad else "（没留下痕迹）" if blank else ""))
                    self.log(f"realtime: draw {a.get('part') or ''} {len(paths)} stroke(s) -> {'ok' if not bad else f'{bad} failed'}")
                    self.want_image = True  # the drawing can only be judged by eye
                    if blank:
                        self.log("realtime: draw left no mark")
                        self.fails += 1
                        self._output(c["call_id"], "这一笔在屏幕上没有留下任何痕迹：说明这里现在不能画（不在画布上，或者不是画笔状态）。"
                                                   "看新截图找出原因，进入能画的状态后再重画这一部分。")
                        answered.add(c["call_id"])
                        changed = True
                        break
                    self._output(c["call_id"], "画好了这一部分。看新截图：确认笔画真的出现在画布上、位置和比例对不对，再画下一个部件；全部画完再 done" if not bad else f"{bad} 笔失败")
                    answered.add(c["call_id"])
                    changed = True
                    continue
                if name == "click_on":
                    t0 = time.perf_counter()
                    xy = await self._locate(str(a.get("what", "")))
                    if not xy:
                        seen = getattr(self, "locate_seen", "")
                        self.log(f"realtime: click_on {a.get('what')!r} -> not found ({seen})")
                        self.fails += 1
                        self._output(c["call_id"], "在当前窗口里没找到这个东西" + (f"。现在看到的是：{seen}。"
                                     "如果不在该在的页面，先切到对的页面/标签再找" if seen else ""))
                        answered.add(c["call_id"])
                        break
                    op = {"op": "right" if a.get("right") else "double" if a.get("double") else "click",
                          "x": xy[0], "y": xy[1]}
                    risky = self._risky({**op, "name_hint": a.get("what")}, bool(a.get("irreversible")))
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
                    self.last_point = [op["x"], op["y"]]
                    if ok:
                        await self._follow_front()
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
                if name == "precise":
                    self.log(f"realtime: precise {str(a.get('goal'))[:100]!r}")
                    result = await self._slow(str(a.get("goal") or self.request), turn0)
                    self._output(c["call_id"], result)
                    answered.add(c["call_id"])
                    changed = True
                    continue
                if name == "look_closely":
                    await self.hands.status("thinking", "仔细看屏幕…", self.steps)
                    result = await self._look(str(a.get("question", "")))
                    self._output(c["call_id"], result)
                    answered.add(c["call_id"])
                    continue
                op = self._op(name, a)
                # Frame fence: an action aimed at an element number or a spot
                # on the screen the model saw is void once an earlier action in
                # this reply has changed that screen.
                if op and changed and (op.get("id") is not None or op.get("x") is not None or op.get("path")):
                    if await self._screen_changed(sig0):
                        self.log(f"realtime: {name} skipped, the screen changed under it")
                        self._output(c["call_id"], "没执行：前一步已经让画面变了，这一步是按旧画面定的位置。看新屏幕再决定。")
                        answered.add(c["call_id"])
                        break
                if op and op.get("op") in ("type", "key") and self.work_pid:
                    op["expect_pid"] = self.work_pid  # keys go to the app the task is working in, or nowhere
                sig = json.dumps(op, sort_keys=True, ensure_ascii=False) if op else ""
                # Pressing the same button again right after it (only looks in
                # between) undoes a toggle. Ask once to check first.
                if op and op.get("op") == "press" and op.get("id") is not None:
                    pel = next((e for e in self.obs.get("elements", []) if e.get("id") == op["id"]), {})
                    pname = pel.get("name") or ""
                    pkey = f"{pname}@{round(pel.get('x', 0) / 12)},{round(pel.get('y', 0) / 12)}"  # same button, same place
                    if pname and self.last_press == pkey and pkey != self.toggle_warned:
                        self.toggle_warned = pkey
                        self.log(f"realtime: asked to check before pressing {pname!r} again")
                        self.want_image = True
                        self._output(c["call_id"], f"没点：你刚点过「{pname}」。很多按钮是开关，再点一次会把刚才的效果关掉。"
                                                   "先看新截图它是不是已经生效；确实没生效再点。")
                        answered.add(c["call_id"])
                        break
                # Going round in circles (esc, cmd+k, esc, cmd+k…): this way does not work.
                if op and op.get("op") == "key" and self.recent_ops[-8:].count(sig) >= 3:
                    self.log(f"realtime: blocked a looping {name} {a}")
                    self.fails += 1
                    self._output(c["call_id"], "已拦截：你在反复做同样的操作，这条路走不通。不要再试了，"
                                               "根据现在看到的直接 done：做成了就说结果，没做成就如实告诉用户（例如没找到这个人）。")
                    answered.add(c["call_id"])
                    break
                # A third identical action within the last few (shortcuts in
                # between do not count: cmd+l, the same URL, cmd+l, the same URL…).
                if op and op.get("op") not in ("scroll", "key") and self.recent_ops[-6:].count(sig) >= 2:
                    self.log(f"realtime: blocked a third identical {name} {a}")
                    self.fails += 1
                    self._output(c["call_id"], "已拦截：同一个操作刚连续做过两次。先看新截图判断它其实已经生效了没有；"
                                               "已经生效就调用 done，没生效就换一种做法（快捷键、别的元素）。")
                    answered.add(c["call_id"])
                    break
                if op is None:
                    self._output(c["call_id"], f"没有工具 {name}")
                    answered.add(c["call_id"])
                    continue
                label = describe(op, self.obs)
                risky = self._risky(op, bool(a.get("irreversible")))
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
                pel = next((e for e in self.obs.get("elements", []) if e.get("id") == op.get("id")), {}) \
                    if op.get("op") == "press" else {}
                self.last_press = f"{pel.get('name') or ''}@{round(pel.get('x', 0) / 12)},{round(pel.get('y', 0) / 12)}" \
                    if pel.get("name") else ""
                self.last_point = self._landing(op)
                if r.get("ok") and op.get("op") == "open" and r.get("pid"):
                    self.work_pid = int(r["pid"])
                elif r.get("ok") and op.get("op") in ("press", "click", "double", "right"):
                    await self._follow_front()  # a deliberate click may bring another app forward
                ok = r.get("ok")
                self.steps.append(label + ("" if ok else f"（失败：{r.get('error')}）"))
                self.log(f"realtime: {name} {json.dumps(a, ensure_ascii=False)[:120]} [{label}] -> {'ok' if ok else r.get('error')}")
                self._output(c["call_id"], "成功" if ok else f"失败：{r.get('error')}")
                answered.add(c["call_id"])
                changed = True
                if not ok:
                    break
                # Short settle, then the next observation shows the result.
                # Settle: actions that change what is on screen wait until two
                # frames agree (fast when nothing moves, patient when a page loads);
                # plain typing only needs a beat.
                if op.get("op") in ("open", "press", "click", "double", "right", "scroll") or op.get("enter") \
                        or (op.get("op") == "key" and op.get("combo") not in ("esc", "escape")):
                    await self._settle(1.5 if op.get("op") == "open" or op.get("enter") else 1.0)
                else:
                    await asyncio.sleep(0.12)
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
                marks = any(x.startswith("圈出") for x in self.steps)  # Glide's own marks are not in screenshots
                # A claim of having done something with no action behind it ("已撤回"
                # after 0 steps) is checked too; plain answers are not.
                claimed = not self.steps and re.search(r"^(已|已经|完成|搞定|做好|好了)|已.{0,6}(好|完|成|撤回|发送|删除|关闭|打开)", finished or "")
                if ((self.steps and not only_keys and not all_failed and not marks) or claimed) and self.rt.get("verify", True):
                    asyncio.create_task(self._verify(self.request, list(self.steps), finished, self.turn))
                return
            self.rounds += 1
            if self.rounds >= int(self.rt.get("max_rounds", 12)):
                await self.hands.status("error", "步数用完，没有完成", self.steps)
                return
            if self.fails >= 3 and not self.escalated and self.turn == turn0:
                # The fast model keeps missing: the strong one does the rest (MiniSkydive-style takeover).
                self.escalated = True
                self.log(f"realtime: {self.fails} failures, handing over to {self.precise.spec['model']}")
                result = await self._slow(self.request, turn0)
                self.outbox.put_nowait(_ev("conversation.item.create", item={
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text":
                        f"（刚才连续没做成，已交给强模型接手：{result}。看最新屏幕，做完了就 done，没做完就接着做。）"}]}))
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

    def _risky(self, op: dict, flagged: bool = False) -> str | None:
        """What an action would do that cannot be taken back, if anything:
        the model's own flag, a button whose name says so, or Enter right
        after typing when the request is to send something."""
        name = op.get("name_hint") or ""
        if op.get("op") in ("press", "click", "double", "right") and op.get("id") is not None and not name:
            name = next((e.get("name") or "" for e in self.obs.get("elements", []) if e["id"] == op["id"]), "")
        t = op.get("text", "")
        if flagged:
            if op.get("op") == "type":
                return f"提交「{t[:12]}{'…' if len(t) > 12 else ''}」"
            return f"执行「{name[:12] or op.get('combo') or '这一步'}」（无法撤回）"
        if op.get("op") in ("press", "click") and name and (len(name) <= 12 or op.get("name_hint")):
            for word, what in (("发送", "发送"), ("Send", "发送"), ("删除", "删除"), ("Delete", "删除"),
                               ("永久", "永久删除"), ("支付", "支付"), ("付款", "付款"), ("购买", "购买"), ("提交", "提交")):
                if word in name:
                    return f"点击「{name}」（{what}）"
        sending = re.search(r"发给|发送|发一|发个|回复|告诉他|告诉她|send|reply|提交", self.request or "", re.I)
        if sending and op.get("op") == "type" and op.get("enter"):
            return f"发送「{t[:12]}{'…' if len(t) > 12 else ''}」"
        if sending and op.get("op") == "key" and op.get("combo", "").lower() in ("return", "enter", "cmd+return", "cmd+enter") \
                and self.steps and ("输入" in self.steps[-1] or "cmd+v" in self.steps[-1]):
            return "发送刚输入的内容"
        return None

    async def _verify(self, request: str, steps: list[str], claim: str, turn: int) -> None:
        """Slow check after a task with real actions: does the screen agree with
        what Glide told the user? If not, correct the message (no more actions)."""
        await asyncio.sleep(0.8)  # let the app finish drawing
        try:
            obs = await self.hands.observe(screenshot=True)
            shot = obs.get("screenshot")
            if not shot or turn != self.turn:
                return
            prompt = (f"用户的要求：{request}\n动作前最前面的 App：{getattr(self, 'before', '-')}\n"
                      f"助手做了：{'；'.join(steps)}\n助手告诉用户：{claim}\n"
                      f"现在最前面的 App：{obs.get('app')}，窗口：{obs.get('window') or '-'}（截图是整个屏幕，后面可能露出别的 App；屏幕上常驻的悬浮工具条、输入条与任务无关，忽略）。\n"
                      "判断助手的结论是否被截图明确推翻：只看用户要求的核心结果（做成了/没做成、答案数值），忽略空格、标点、措辞；"
                      "只按要求本身判断（例如关掉一个标签页不要求窗口消失；关掉标签页/窗口后显示的是另一个标签页或后面别的窗口是正常的，只看被关的那个（动作前的那个）是否还在；打开聊天不要求有新消息；但打开某人/某群的聊天，聊天标题必须是这个人/群，打开的是别的会话（包括标题同名的 AI 助手对话）就是没做成）。"
                      "只有截图清楚显示结果和结论相反时才 agree=false；看不到、看不清或无法判断时一律 agree=true。"
                      "先看清再判断。只回复 JSON：{\"seen\": \"截图里和要求相关的关键事实（如聊天窗口顶部的会话名、输入框内容、显示的结果）\", "
                      "\"agree\": true/false, \"say\": \"agree=false 时，一句话说清实际结果\"}")
            # The stronger vision model: this runs after the reply, so its extra
            # second costs nothing, and a wrong "更正" is worse than none.
            checker = self.vision if self.rt.get("verify_strong", True) else self.checker
            msgs = [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}}]}]
            try:
                r = await checker.json(msgs, max_tokens=300)
            except Exception as exc:  # noqa: BLE001 - the strong model failed: the fast one still checks
                self.log(f"realtime: verify with {checker.spec['model']} failed ({str(exc)[:80]}), using the fast checker")
                checker = self.checker
                r = await checker.json(msgs, max_tokens=300)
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
            r = await asyncio.wait_for(self.checker.json([{"role": "user", "content": [
                {"type": "text", "text": f"这张截图是 {s['width']}x{s['height']} 像素。找到：{what}。必须确实是这个东西，不要用相近的别的控件代替。"
                 "只回复 JSON：{\"found\": true/false, \"x\": 中心点横坐标, \"y\": 中心点纵坐标}（截图像素）。"
                 "找不到时 {\"found\": false, \"seen\": \"一句话：现在是什么界面、有哪些主要按钮/入口\"}。"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s["image"]}}]}], max_tokens=80), 12)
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
            r = await asyncio.wait_for(self.vision.json([{"role": "user", "content": [
                {"type": "text", "text": f"看这张屏幕截图回答，只回复 JSON：{{\"answer\": \"…\"}}。问题：{question}"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s["image"]}}]}], max_tokens=400), 20)
            return str(r.get("answer", ""))[:800]
        except Exception as exc:  # noqa: BLE001
            return f"看图失败：{exc}"[:200]
