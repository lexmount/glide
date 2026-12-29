"""The task loop: observe the front app's accessibility elements, ask the
planner for the next few actions and whether the task is done, run them,
repeat. One model call per step; a screenshot only when the list is not
enough. Recent tasks are kept so "不对，撤回" or "再长一点" refer back."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time

from .hands import Hands
from .llm import LLM

SYSTEM = """你是 Glide，替用户操作这台 Mac 的助手。每一步你会拿到：屏幕截图、当前最前面的 App、它窗口里可操作的界面元素清单（带编号，坐标是截图像素）、正在运行的 App、最近的任务记录。先看截图理解界面，再决定操作。你只回复一个 JSON 对象，不要别的文字：

{"plan": "一句话说明这一步要做什么", "actions": [...], "done": false, "say": ""}

actions 里每一项是下面之一（按顺序执行）：
- {"op":"open","app":"飞书"}  打开或切换到某个 App（用它显示的名字）
- {"op":"press","id":12}  点击/按下清单里的元素（有编号时优先用它，最准）
- {"op":"click","x":430,"y":150}  点击截图上的像素位置（清单里没有这个东西时用，如图片、画布、读不到元素的 App）；"double":true 双击
- {"op":"type","id":7,"text":"内容","enter":true}  点进输入框并输入文字；enter=true 表示输入后按回车（发送消息、提交搜索）；"replace":true 表示先清空原内容
- {"op":"type","text":"内容"}  不点击，直接在当前光标处输入
- {"op":"key","combo":"cmd+k"}  快捷键，例如 cmd+k、cmd+f、return、esc、cmd+l、cmd+n、cmd+z
- {"op":"right","id":12}  右键点击元素（打开上下文菜单，例如撤回消息）
- {"op":"scroll","id":3,"dy":-5}  在元素上滚动，dy 负数向下
- {"op":"wait","ms":800}  等界面加载
- {"op":"capture_window","app":"Safari"}  把某个 App 的窗口截图复制到剪贴板（之后可用 cmd+v 粘贴发送）
- {"op":"look"}  截图太小看不清、或者你拿不准时，请求更强的看图模型看下一步

规则：
1. 截图里看到的东西清单里有对应编号就用编号，没有就用 click 坐标，不要猜不存在的编号。界面会变化的操作（打开 App、搜索、进入聊天、打开菜单）之后就结束本步，等新的截图再继续。
2. 一步可以放多个不会互相影响的动作，越少来回越快。
3. 任务完成（或者用户只是提问且你已能回答）时 done=true，say 用一两句中文告诉用户结果。提问类任务：截图上已经能看到答案就直接回答，不要多余的点击；看不到再去找。
4. 聊天软件发消息：先搜索并进入和对方的聊天，确认标题是对方名字，再在消息输入框 type 内容并 enter=true。飞书搜索用 cmd+k。
5. 用户说"不对/撤回/算了"时，结合最近任务记录理解他指的是什么。撤回飞书消息：右键自己刚发的那条消息，再点"撤回"。
6. 写作类要求（润色、加长）由你直接写出完整文字，用 type 配合 "replace":true 替换原文。
7. 不要退出 App、不要关闭窗口、不要删除文件，除非用户明确要求。
8. 实在做不到时 done=true，say 说明原因。
9. 任务来自语音识别，人名、群名可能是同音或近音字（如"孙向慧"其实是"孙相会"）。搜索结果或屏幕上有读音相近的名字时，按屏幕上的为准。
10. 用户的话不是给你的指令（在和别人聊天、自言自语、感叹、没说完的半句话）时：actions 为空，done=true，say 为空字符串，不要回应。"""


STOP_ONLY = re.compile(r"^(停|停下|停下来|停一下|停止|别做了|别弄了|算了|取消|stop)[。！!.\s]*$", re.I)

INTENT = """你在给语音助手 Glide 做判断。麦克风一直开着，会听到用户对 Glide 下的指令，也会听到用户和别人聊天、打电话、自言自语。
根据这句话（以及 Glide 正在做的事、最近的任务）判断它属于哪类，只回复 JSON：{"kind": "command" | "stop" | "chat"}
- command：让 Glide 做事或回答问题（知识、建议、写东西都算），跟它打招呼，问它是谁、会什么，包括纠正/补充正在做的事（"不对，改成…""再长一点""撤回"）、问屏幕上的东西。以电脑上的动作开头的（输入、写、回复、发、点、打开、搜……）是 command，后面跟着的是要处理的内容，内容本身像聊天也一样。
- stop：让 Glide 停下（"停""别弄了""等一下"）。
- chat：不是对 Glide 说的，或者没说完、听不出要做什么。拿不准时选 chat。"""


def fmt_obs(obs: dict, shot: dict | None = None, limit_chars: int = 9000, scaled: bool = False) -> str:
    """With a screenshot, element positions are given in its pixels (or, with
    `scaled`, from 0 to 1000 across and down it), so the model reads one
    coordinate system."""
    k = shot["pt_per_px"] if shot else 1.0
    kx, ky = (k * shot["width"] / 1000, k * shot["height"] / 1000) if shot and scaled else (k, k)
    ox, oy = (shot["origin_x"], shot["origin_y"]) if shot else (0, 0)
    now = time.localtime()
    lines = [f"现在是 {time.strftime('%Y-%m-%d %H:%M', now)}，星期{'一二三四五六日'[now.tm_wday]}", f"最前面的 App：{obs.get('app')}（{obs.get('bundle')}） 窗口：{obs.get('window') or '-'}"]
    lines.append("正在运行：" + "、".join(obs.get("apps", [])[:30]))
    lines.append("元素清单（编号 角色 名称 [当前值] @中心坐标）：")
    used = 0
    # In a browser or web-based app, say which controls are the app's own
    # (back, address bar, tabs) and which are on the page.
    web_page = any(e.get("web") for e in obs.get("elements", []))
    if web_page:
        lines[-1] += "  标“App界面”的是浏览器/App 自己的按钮（后退、地址栏、标签页等），其余在网页内容里"
    below = False
    for e in obs.get("elements", []):
        if e.get("off") and not below:
            below = True
            lines.append("—— 下面这些在可视区域外（要滚动才看得到），可以直接按编号操作，会自动滚过去 ——")
        s = f"[{e['id']}] {'App界面 ' if web_page and not e.get('web') else ''}{e['role']} {json.dumps(e.get('name', ''), ensure_ascii=False)}"
        if e.get("state"):
            s += f" ({e['state']})"
        if e.get("value"):
            s += f" 值={json.dumps(e['value'], ensure_ascii=False)}"
        if not e.get("off"):
            s += f" @{round((e['x'] - ox) / kx)},{round((e['y'] - oy) / ky)}"
        used += len(s)
        if used > limit_chars:
            lines.append(f"…（还有 {len(obs['elements']) - e['id'] + 1} 个元素未列出）")
            break
        lines.append(s)
    if not obs.get("elements"):
        lines.append("（没有读到元素，看截图用 click 坐标操作）" if shot else "（没有读到元素，需要的话用 look 看截图）")
    return "\n".join(lines)


def describe(a: dict, obs: dict) -> str:
    names = {e["id"]: e.get("name", "") for e in obs.get("elements", [])}
    op = a.get("op")
    if op == "open":
        return f"打开 {a.get('app')}"
    if op in ("press", "right", "click", "double"):
        verb = {"right": "右键", "double": "双击"}.get(op, "点击")
        return f"{verb} {a.get('name_hint') or names.get(a.get('id')) or a.get('id') or '屏幕上的位置'}"
    if op == "type":
        t = a.get("text", "")
        return f"输入「{t[:24]}{'…' if len(t) > 24 else ''}」" + ("并回车" if a.get("enter") else "")
    if op == "key":
        return f"按 {a.get('combo')}" + (f" ×{a['times']}" if a.get("times", 1) > 1 else "")
    if op == "select":
        return f"选中 {names.get(a.get('id')) or '文字'}"
    if op == "mark":
        return f"圈出 {names.get(a.get('id'), a.get('text') or '位置')}"
    if op == "hover":
        return f"指向 {names.get(a.get('id')) or a.get('name_hint') or ''}"
    if op == "drag":
        return "拖动"
    if op == "scroll":
        return f"向{'上' if (a.get('dy') or 0) > 0 else '下'}滚 {abs(int(a.get('dy') or 0))} 行"
    if op == "release":
        return "松手"
    if op == "capture_window":
        return f"截取 {a.get('app')} 窗口"
    return op or "?"


async def intent(llm: LLM, text: str, running: str | None, past: str, log) -> str:
    """command, stop or chat, for speech heard in always-listening mode."""
    user = f"Glide 正在做：{running or '（空闲）'}\n最近的任务：\n{past or '（无）'}\n\n听到的话：{text}"
    try:
        r = await llm.json([{"role": "system", "content": INTENT}, {"role": "user", "content": user}], max_tokens=40)
    except Exception as exc:  # noqa: BLE001 - fall back to treating it as a command
        log(f"intent check failed ({exc}); treating as a command")
        return "command"
    kind = str(r.get("kind", "chat"))
    return kind if kind in ("command", "stop", "chat") else "chat"


class Agent:
    def __init__(self, cfg: dict, hands: Hands, log=print, lexicon=None):
        self.cfg = cfg
        self.hands = hands
        self.planner = LLM(cfg["planner"])
        self.vision = LLM(cfg["vision"])
        self.history: list[dict] = []  # recent tasks: request, steps, result
        self.log = log
        self.lexicon = lexicon
        # Cleared while the user is talking: no action runs until we know
        # whether they are correcting us.
        self.gate = asyncio.Event()
        self.gate.set()

    async def intent(self, text: str, running: str | None) -> str:
        return await intent(self.planner, text, running, self._history_text(), self.log)

    def _history_text(self) -> str:
        if not self.history:
            return "（无）"
        out = []
        for h in self.history[-4:]:
            out.append(f"- 用户：{h['task']} → 做了：{'；'.join(h['steps'][-8:]) or '无'} → 结果：{h['result']}")
        return "\n".join(out)

    async def run(self, task: str) -> str:
        rec = {"task": task, "steps": [], "result": "进行中", "t": time.time()}
        prior = self._history_text()
        self.history.append(rec)
        self.history = self.history[-8:]
        turns: list[dict] = []
        want_look = False
        t_start = time.perf_counter()
        try:
            health = await self.hands.call("/health")
            missing = [n for k, n in (("ax", "辅助功能"), ("screen", "屏幕录制")) if not health.get(k)]
            if not health.get("ax"):
                msg = "Glide 缺少权限：" + "、".join(missing) + "。请在 系统设置 → 隐私与安全性 里打开，然后重开 Glide"
                rec["result"] = msg
                await self.hands.status("error", msg, [])
                return msg
            looks = 0
            for step in range(self.cfg["max_steps"]):
                await self.hands.status("thinking", task, rec["steps"])
                t0 = time.perf_counter()
                with_shot = want_look or self.cfg.get("screenshot", "always") == "always"
                obs = await self.hands.observe(screenshot=with_shot)
                t_obs = (time.perf_counter() - t0) * 1000
                if self.lexicon:
                    self.lexicon.see(obs)
                shot = obs.get("screenshot") if with_shot else None
                if with_shot and not shot:
                    if want_look:
                        raise RuntimeError("截不了屏（屏幕录制权限没开？）" + str(obs.get("screenshot_error", ""))[:80])
                    self.log(f"screenshot failed, element list only: {str(obs.get('screenshot_error', ''))[:120]}")
                user = [f"任务：{task}", f"最近的任务记录：\n{prior}",
                        "本任务已执行：" + ("；".join(rec["steps"]) if rec["steps"] else "（还没有）"),
                        fmt_obs(obs, shot)]
                if turns:
                    user.append("上一步的执行结果：" + turns[-1]["feedback"])
                content: list | str = "\n\n".join(user)
                llm = self.vision if want_look else self.planner
                if shot:
                    content = [{"type": "text", "text": content + f"\n\n附上屏幕截图（{shot['width']}x{shot['height']} 像素）。click 的 x,y 用截图像素。"},
                               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + shot["image"]}}]
                reply = await llm.json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}])
                self.log(f"step {step + 1}: observe {t_obs:.0f} ms ({len(obs.get('elements', []))} el, AX {obs.get('read_ms')} ms), "
                         f"{llm.spec['model']} {llm.last_ms:.0f} ms -> {json.dumps(reply, ensure_ascii=False)[:400]}")
                want_look = False
                feedback = []
                for a in reply.get("actions") or []:
                    op = a.get("op")
                    if op == "wait":
                        await asyncio.sleep(min(3000, int(a.get("ms", 500))) / 1000)
                        continue
                    if op == "look":
                        looks += 1
                        if looks > 3:
                            raise RuntimeError("连续看了几次屏幕仍找不到办法")
                        want_look = True
                        continue
                    if op == "click" and a.get("double"):
                        a = {**a, "op": "double"}
                    if a.get("op") in ("click", "double", "right") and shot and "x" in a:  # screenshot pixels -> screen points
                        k = shot["pt_per_px"]
                        a = {**a, "x": shot["origin_x"] + float(a["x"]) * k, "y": shot["origin_y"] + float(a["y"]) * k}
                    await self.gate.wait()
                    label = describe(a, obs)
                    await self.hands.status("acting", reply.get("plan") or task, rec["steps"] + [label])
                    r = await self.hands.act(a)
                    rec["steps"].append(label + ("" if r.get("ok") else f"（失败：{r.get('error')}）"))
                    feedback.append(label + (" 成功" if r.get("ok") else f" 失败：{r.get('error')}"))
                    if not r.get("ok"):
                        break
                    await asyncio.sleep(0.25 if op in ("type", "key") else 0.4 if op != "open" else 0.8)
                turns.append({"feedback": "；".join(feedback) or "（没有动作）"})
                if reply.get("done") and not rec["steps"] and not (reply.get("say") or "").strip():
                    self.history.remove(rec)
                    self.log("not a command, ignored")
                    await self.hands.status("idle", "")
                    return ""
                if reply.get("done"):
                    say = reply.get("say") or "完成了"
                    rec["result"] = say
                    secs = time.perf_counter() - t_start
                    self.log(f"done in {secs:.1f} s, {step + 1} step(s): {say}")
                    await self.hands.status("done", say, rec["steps"])
                    if self.cfg.get("speak"):
                        subprocess.Popen(["say", say])
                    return say
            rec["result"] = "步数用完，没有完成"
            await self.hands.status("error", rec["result"], rec["steps"])
            return rec["result"]
        except asyncio.CancelledError:
            rec["result"] = "被用户打断"
            raise
        except Exception as exc:  # noqa: BLE001
            rec["result"] = f"出错：{exc}"[:200]
            self.log(f"error: {exc}")
            await self.hands.status("error", rec["result"], rec["steps"])
            return rec["result"]
