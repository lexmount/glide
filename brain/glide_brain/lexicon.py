"""Words the speech recognizer should expect, gathered without any setup:
command words and app names built in, Feishu chat and contact names from
lark-cli (when it is installed and signed in), and names seen on screen while
tasks run. They go to Doubao as hotwords, and recent requests plus what is on
screen go as dialog context, so "孙相会" stops coming back as "孙向慧"."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from pathlib import Path

from . import config

CACHE = config.SUPPORT_DIR / "lexicon.json"
FEISHU_TTL = 30 * 60
SCREEN_KEEP = 300

BUILTIN = [
    # apps
    "飞书", "Lark", "备忘录", "Safari", "Chrome", "微信", "企业微信", "钉钉", "访达", "Finder", "系统设置",
    "日历", "提醒事项", "邮件", "信息", "音乐", "照片", "预览", "终端", "Terminal", "VS Code", "Cursor",
    "Xcode", "Notion", "Slack", "Zoom", "腾讯会议", "QQ", "网易云音乐", "Keynote", "Pages", "Numbers",
    "Word", "Excel", "PowerPoint", "Glide",
    # what people ask for
    "撤回", "润色", "扩写", "加长", "缩短", "精简", "截图", "截屏", "发给", "转发", "置顶", "群聊", "私聊",
    "新建", "备忘", "搜索", "打开", "关掉", "撤销", "重做", "复制", "粘贴", "回复", "@所有人", "表情",
    "文档", "多维表格", "日程", "会议", "妙记", "云文档", "知识库",
    # websites people name
    "GitHub", "github.com", "bilibili", "B站", "百度", "百度百科", "知乎", "淘宝", "京东", "抖音", "小红书",
    "微博", "YouTube", "Google", "谷歌", "OpenAI", "ChatGPT", "Claude", "点com", "点cn", "网址", "标签页",
]

_CJK = re.compile(r"[\u4e00-\u9fff]")
_JUNK = re.compile(r"^[\d\s:：/.\-年月日周时分秒]+$")
_SCREEN_ROLES = {"StaticText", "Button", "Cell", "Row", "Link", "MenuItem", "Tab", "RadioButton", "Heading"}


def _lark() -> str | None:
    return shutil.which("lark-cli") or next(
        (p for p in ("/opt/homebrew/bin/lark-cli", "/usr/local/bin/lark-cli") if Path(p).exists()), None)


class Lexicon:
    def __init__(self):
        self.feishu: list[str] = []
        self.feishu_at = 0.0
        self.screen: dict[str, float] = {}  # word -> last seen
        self.heard: list[str] = []  # recent requests, newest last
        self.now_app = ""
        self.now_names: list[str] = []
        self._load()

    def _load(self) -> None:
        try:
            d = json.loads(CACHE.read_text())
        except (OSError, ValueError):
            return
        self.feishu = d.get("feishu", [])
        self.feishu_at = d.get("feishu_at", 0.0)
        self.screen = d.get("screen", {})

    def _save(self) -> None:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"feishu": self.feishu, "feishu_at": self.feishu_at, "screen": self.screen},
                                    ensure_ascii=False))

    async def refresh_feishu(self, log=print) -> None:
        """Recent chats (people and groups), most active first."""
        if time.time() - self.feishu_at < FEISHU_TTL and self.feishu:
            return
        exe = _lark()
        if not exe:
            return
        names: list[str] = []
        token = ""
        for _ in range(3):
            args = [exe, "im", "+chat-list", "--as", "user", "--types=p2p,group", "--sort", "active_time",
                    "--page-size", "100"] + (["--page-token", token] if token else [])
            try:
                p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.DEVNULL)
                out, _ = await asyncio.wait_for(p.communicate(), 15)
                data = json.loads(out)["data"]
            except (OSError, ValueError, KeyError, TimeoutError) as exc:
                log(f"lexicon: feishu chats unavailable ({type(exc).__name__})")
                break
            for c in data.get("chats", []):
                # p2p chats with several people come back as "王枫, 李望, 孙相会"
                for n in re.split(r"[,，、]\s*", c.get("name") or ""):
                    n = n.strip()
                    if 1 < len(n) <= 20 and n not in names:
                        names.append(n)
            token = data.get("page_token") or ""
            if not data.get("has_more") or not token:
                break
        if names:
            self.feishu, self.feishu_at = names, time.time()
            self._save()
            log(f"lexicon: {len(names)} feishu names")

    def see(self, obs: dict) -> None:
        """Remember short names on screen (contacts, groups, buttons)."""
        now = time.time()
        names = []
        for e in obs.get("elements", []):
            n = (e.get("name") or "").strip()
            if e.get("role") in _SCREEN_ROLES and 2 <= len(n) <= 16 and _CJK.search(n) and not _JUNK.match(n):
                names.append(n)
                self.screen[n] = now
        self.now_app = obs.get("app") or ""
        self.now_names = names[:60]
        if len(self.screen) > SCREEN_KEEP:
            keep = sorted(self.screen.items(), key=lambda kv: kv[1], reverse=True)[:SCREEN_KEEP]
            self.screen = dict(keep)
        self._save()

    def remember(self, text: str) -> None:
        self.heard = (self.heard + [text])[-5:]

    def hotwords(self) -> list[str]:
        out: list[str] = []
        seen = set()
        recent = sorted(self.screen, key=self.screen.get, reverse=True)
        for w in BUILTIN + self.feishu + recent:  # built-ins first: never cut by a long contact list
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out[:2000]

    def corpus(self) -> dict:
        ctx: dict = {"hotwords": [{"word": w} for w in self.hotwords()]}
        data = [{"text": t} for t in self.heard[-3:]]
        if self.now_app:
            data.append({"text": f"屏幕上是{self.now_app}：" + "、".join(self.now_names[:40])})
        if data:
            ctx["context_type"] = "dialog_ctx"
            ctx["context_data"] = data
        return {"context": json.dumps(ctx, ensure_ascii=False)}
