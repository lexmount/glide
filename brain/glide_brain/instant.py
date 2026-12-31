"""Bilingual (EN + ZH) zero-LLM instant commands (ported from Freefall & Opensky).

Matches unambiguous local desktop commands in <1 ms with zero model latency:
- scroll up/down [N] / 向下滚动 / 向上滚动
- next tab / previous tab / 下一个标签页 / 上一个标签页
- zoom in / zoom out / 放大 / 缩小
- undo / 撤销
- reload / refresh / 刷新
- go back / go forward / 返回 / 前进
- press <chord>
Any phrase with additional clauses ("and", "then", "然后", "并", punctuation)
returns None and passes directly to the model.
"""

from __future__ import annotations

import re
import sys

_TASKY = re.compile(
    r"\b(and|then|into|with|for|from|about|after|before|until|that|which|if)\b|然后|并且|接着|再|[,;:!?，；：！？]",
    re.I,
)
_POLITE = re.compile(r"^(?:please\s+|hey\s+glide[,\s]+|glide[,\s]+|can you\s+|could you\s+|请|帮我|给我)+", re.I)
_SCROLL_EN = re.compile(r"^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d{1,2}))?(?:\s+(?:lines|steps|notches|pages?))?$", re.I)
_SCROLL_ZH = re.compile(r"^(?:向|往)?(上|下)(?:面|边)?(?:滚|滚动|滑|滑动|翻|翻页)(?:一下|一点)?$")
_TAB_EN = re.compile(r"^(?:(?:go|switch)\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+tab$", re.I)
_TAB_ZH = re.compile(r"^(?:切到|切换到)?(下|上)一个标签页?$")
_ZOOM_EN = re.compile(r"^zoom\s+(in|out)$", re.I)
_UNDO = re.compile(r"^(?:undo(?:\s+(?:that|it))?|撤销|撤回一下)$", re.I)
_RELOAD = re.compile(r"^(?:reload|refresh)(?:\s+(?:the|this)\s+page)?$|^刷新(?:页面|一下)?$", re.I)
_PRESS = re.compile(r"^press\s+([a-z0-9+\-]+)$", re.I)
# Strictly non-destructive navigation/dismiss keys; anything irreversible
# (delete, backspace, enter, return, cmd+delete, cmd+q, cmd+w, etc.) passes
# through Glide's normal confirmation flow.
_SAFE_PRESS_KEYS = frozenset({
    "escape", "esc", "space", "tab", "shift+tab",
    "up", "down", "left", "right", "pageup", "pagedown", "home", "end", "f5",
})


def match_instant(text: str, *, platform: str | None = None) -> tuple[dict, str] | None:
    """Return `(op_dict, human_label)` if `text` is an unambiguous zero-LLM command."""
    raw = (text or "").strip().rstrip(".。!！~～")
    if not raw or len(raw) > 48 or _TASKY.search(raw):
        return None
    clean = _POLITE.sub("", raw).strip()
    if not clean:
        return None
    plat = platform or sys.platform
    mod = "cmd" if plat == "darwin" else "ctrl"

    if m := _SCROLL_EN.match(clean):
        direction = m.group(1).lower()
        n = int(m.group(2)) if m.group(2) else 5
        dy = n if direction == "up" else -n
        return {"op": "scroll", "dy": dy}, f"scroll {direction}"

    if m := _SCROLL_ZH.match(clean):
        up = m.group(1) == "上"
        return {"op": "scroll", "dy": 5 if up else -5}, "向上滚动" if up else "向下滚动"

    if m := _TAB_EN.match(clean):
        nxt = m.group(1).lower() == "next"
        return {"op": "key", "combo": "ctrl+tab" if nxt else "ctrl+shift+tab"}, f"{'next' if nxt else 'previous'} tab"

    if m := _TAB_ZH.match(clean):
        nxt = m.group(1) == "下"
        return {"op": "key", "combo": "ctrl+tab" if nxt else "ctrl+shift+tab"}, "下一个标签页" if nxt else "上一个标签页"

    if m := _ZOOM_EN.match(clean):
        zin = m.group(1).lower() == "in"
        return {"op": "key", "combo": f"{mod}+=" if zin else f"{mod}+-"}, f"zoom {'in' if zin else 'out'}"

    if _UNDO.match(clean):
        return {"op": "key", "combo": f"{mod}+z"}, "undo"

    if _RELOAD.match(clean):
        return {"op": "key", "combo": f"{mod}+r"}, "reload"

    if m := _PRESS.match(clean):
        combo = m.group(1).lower()
        if combo not in _SAFE_PRESS_KEYS:
            return None
        return {"op": "key", "combo": combo}, f"press {combo}"

    return None
