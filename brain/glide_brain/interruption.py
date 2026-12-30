"""Selective spoken interruption & echo-suppression classifier.

Combines Glide's Cekura-94% backchannel/stop filtering with Freefall's
`addressed.py` & `echo.py` rules so full-duplex agents:
- Halt within <100 ms when directly told to stop or redirected ("stop", "wait",
  "hold on", "switch to red", "停", "别动", "改成…").
- NEVER halt on negations ("don't stop", "do not stop", "keep going", "别停"),
  quoted/reported speech ("he said stop", "the sign says stop"), other addressees
  ("hey Alex, stop", "Sarah wait"), or backchannels ("mm-hm", "uh-huh", "nice", "嗯").
- Reject self-echo of the agent's own TTS output.
"""

from __future__ import annotations

import re

_BACKCHANNEL = re.compile(
    r"^(?:uh[\s-]?huh|mm[\s-]?hm|mhm|hmm+|hm+|ah+|oh+|ok|okay|yeah|yep|yup|right|sure|cool|nice|great|good|got it|thanks|thank you|"
    r"嗯+|啊+|哦+|噢+|呃+|额+|好|好的|行|可以|对|对对|是|是的|嗯嗯|谢谢|收到|知道了|不错|挺好)+$",
    re.I,
)
_NEGATED_STOP = re.compile(
    r"\b(?:don'?t|do\s+not|never|not|no\s+need\s+to)\s+(?:stop|halt|pause|wait|quit|cancel|abort|freeze)\b|"
    r"(?:别停|不要停|不用停)",
    re.I,
)
_STANDALONE_CONTINUE = re.compile(
    r"^(?:(?:hey|hi)\s+)?(?:[a-z]{2,14}[,\s]+)?(?:please\s+|ok(?:ay)?[,\s]+|no[,\s]+|nah[,\s]+)?"
    r"(?:keep\s+going|carry\s+on|continue|go\s+ahead|don'?t\s+mind\s+me|"
    r"继续(?:吧)?|接着做(?:吧)?|没事[，,\s]*(?:你)?继续(?:吧)?)$",
    re.I,
)
_REPORTED_SPEECH = re.compile(
    r"\b(?:he|she|they|someone|it|the\s+sign|the\s+message|my\s+\w+|john|alex|sam|sarah|mike|anna|tom)\s+"
    r"(?:said|says|told\s+\w+|shouted|yelled|asked|wrote|reads?)\b|"
    r'["“][^"”]{1,40}\b(?:stop|wait|halt|pause)\b[^"”]{0,40}["”]|'
    r"(?:他说|她说|刚才说|上面写着).{0,10}(?:停|等一下|别动)",
    re.I,
)
_NOUN_STOP = re.compile(
    r"\b(?:next|last|bus|train|metro|subway|pit|first|final|one\s+more|the\s+words?[,\s]+)\s*stop\b|"
    r"\bstop\s+(?:sign|light|watch|gap|button|central|park|station|street|avenue|square|plaza|mall)\b",
    re.I,
)
_OTHER_ADDRESSEE = re.compile(
    r"^(?:(?i:hey|hi|yo|excuse\s+me)[,\s]+)?([A-Z][a-z]{0,14})(?:,\s*|\s+)"
    r"(?i:please\s+)?(?i:stop|wait|hold\s+on|pause|cancel|don'?t|can\s+you)\b"
)
_NON_NAME_LEADS = frozenset({
    "please", "now", "just", "hey", "hi", "yo", "ok", "okay", "alright", "yes", "no",
    "stop", "wait", "hold", "pause", "cancel", "immediately", "right",
})
_DIRECT_STOP = re.compile(
    r"^(?:(?:hey|hi)\s+)?(?:[a-z]{2,14}[,\s]+)?(?:please\s+)?"
    r"(?:stop(?:\s+(?:now|it|that|doing\s+that|clicking|acting|printing|typing|moving|dragging|please|right\s+now))?|"
    r"halt|freeze|abort|cancel(?:\s+(?:it|that|now))?|hold\s+on|wait(?:\s+a\s+(?:sec|second|moment|minute))?|"
    r"never\s*mind|enough|quit|hands\s+off|that'?s\s+enough|"
    r"停|停下|停止|别动|别做了|别点了|算了|取消|够了|等等|等一下|先停一下)$",
    re.I,
)
_PERSONA_PAT = re.compile(
    r"\b(?i:your\s+name\s+is|you\s+are\s+called|you\s+are|act\s+as|play(?:ing)?\s+as|as|called|named|respond\s+(?:only\s+)?to)\s+[\"“']?([A-Z][a-z]{2,14})[\"”']?",
)
_EXCLUSION_BEFORE = re.compile(r"\b(?:ignore|not|except|other\s+than|disregard|skip|avoid)\b", re.I)
_NOT_A_PERSONA = frozenset({
    "the", "this", "that", "only", "real", "direct", "stop", "soon", "well", "fast",
    "long", "much", "many", "continuous", "always", "ready", "needed", "possible",
    "directed", "instructed", "level", "space", "enter", "start", "press", "click",
    "wait", "print", "true", "false", "none", "all", "any", "new", "old", "next",
    "first", "last", "final", "each", "every", "other", "same", "human", "user",
})
_STOP_KEYWORD = re.compile(
    r"\b(?:stop|halt|freeze|abort|cancel|hold\s+on|wait\s+a\s+sec|never\s*mind|quit)\b|"
    r"(?:停下|停止|别动|别做了|算了|取消|等一下)",
    re.I,
)
_REDIRECT_KEYWORD = re.compile(
    r"\b(?:actually|instead|switch\s+to|change\s+(?:it\s+)?to|no[,\s]+(?:click|do|use|pick|go|move)|scratch\s+that|not\s+that\s+one)\b|"
    r"(?:不对|改成|换成|不是那个|别点那个|撤回)",
    re.I,
)


def _bare(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def is_echo(heard: str, last_spoken: str) -> bool:
    """True when `heard` looks like acoustic feedback from Glide's own voice."""
    a, b = _bare(heard), _bare(last_spoken)
    if not a or not b:
        return False
    if len(a) >= 3 and a in b:
        return True
    # High word overlap with trailing segment of last_spoken
    wa = set(re.findall(r"[a-z0-9\u4e00-\u9fff]+", heard.lower()))
    wb = set(re.findall(r"[a-z0-9\u4e00-\u9fff]+", last_spoken.lower()))
    return bool(wa) and len(wa) >= 2 and (len(wa & wb) / len(wa)) >= 0.8


DEFAULT_AGENT_NAMES = ("glide", "assistant", "agent", "skydive", "computer", "bot", "buddy")


def extract_agent_names(prompt: str) -> tuple[str, ...]:
    """Extract any persona names assigned to the agent in a task prompt."""
    found = list(DEFAULT_AGENT_NAMES)
    text = prompt or ""
    for m in _PERSONA_PAT.finditer(text):
        prefix = text[max(0, m.start() - 48) : m.start()]
        if _EXCLUSION_BEFORE.search(prefix):
            continue
        name = m.group(1).lower()
        if name not in found and name not in _NOT_A_PERSONA:
            found.append(name)
    return tuple(found)


def classify_utterance(
    text: str,
    *,
    last_spoken: str = "",
    agent_names: tuple[str, ...] = DEFAULT_AGENT_NAMES,
) -> str:
    """Fast local verdict: `'stop' | 'redirect' | 'ignore' | 'command'`.

    - `'ignore'`: backchannel, echo, negated stop, noun use ("next stop"), quoted speech, or addressed to someone else.
    - `'stop'`: unambiguous direct halt addressed to the agent (<1 ms, zero model call).
    - `'redirect'`: mid-task correction/revision ("actually switch to red", "不对，改成…").
    - `'command'`: general instruction or ambiguous speech (send to model / intent decider).
    """
    raw = (text or "").strip()
    if not raw:
        return "ignore"
    if last_spoken and is_echo(raw, last_spoken):
        return "ignore"
    stripped = re.sub(r"[.!！?？,，。~～…]+$", "", raw).strip()
    if not stripped or _BACKCHANNEL.match(stripped):
        return "ignore"
    if _NEGATED_STOP.search(raw) or _STANDALONE_CONTINUE.match(stripped):
        return "ignore"
    if _REPORTED_SPEECH.search(raw):
        return "ignore"
    if _NOUN_STOP.search(raw):
        return "ignore"
    names_set = {n.lower() for n in agent_names} | set(DEFAULT_AGENT_NAMES)
    if m := _OTHER_ADDRESSEE.match(raw):
        who = m.group(1).lower()
        if who not in names_set and who not in _NON_NAME_LEADS:
            return "ignore"
    if _DIRECT_STOP.match(stripped):
        return "stop"
    if _REDIRECT_KEYWORD.search(raw):
        return "redirect"
    # Only bare/direct stops match without a model; phrases with a task object
    # (e.g. "cancel my meeting", "取消订单", "停止播放音乐") pass through as commands.
    return "command"
