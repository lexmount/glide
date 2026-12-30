"""Pure-Python, zero-regex text, echo-detection, and error-classification utilities."""

from __future__ import annotations

import socket
import unicodedata
from typing import Any

import httpx

_SENTENCE_END = frozenset("\u3002\uff01\uff1f!?\uff1b;")
_TRAILING_PUNCT = " \t\r\n.!\uff01?\uff1f,\uff0c\u3002~\uff5e\u2026;\uff1b:\uff1a"
_MASK_CHARS = frozenset("•●∙*")
_TRANSPORT_ERROR_MARKERS = (
    "connecterror",
    "connecttimeout",
    "connectionrefused",
    "gaierror",
    "oserror",
    "no route to host",
    "network is unreachable",
    "connect call failed",
    "timed out during opening handshake",
)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


def _is_emoji_char(ch: str) -> bool:
    cp = ord(ch)
    if cp in (0xFE0F, 0x200D):
        return True
    if 0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF:
        return True
    return unicodedata.category(ch) == "So" and cp >= 0x2300


def strip_emoji(text: str) -> str:
    """Remove emoji and pictograph variation selectors without regexes."""
    return "".join(ch for ch in (text or "") if not _is_emoji_char(ch))


def bare_alnum(text: str) -> str:
    """Keep only lowercase Unicode alphanumeric characters."""
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def normalize_key(text: str) -> str:
    """Canonical comparison key ignoring whitespace, underscores, hyphens, and dots."""
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def tokenize_words(text: str) -> list[str]:
    """Language-agnostic tokenizer splitting Latin/digit runs and individual CJK characters."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in (text or "").lower():
        if _is_cjk(ch):
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            tokens.append(ch)
        elif ch.isalnum():
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf.clear()
    if buf:
        tokens.append("".join(buf))
    return tokens


def is_echo(heard: str, last_spoken: str) -> bool:
    """Return True when `heard` is genuine acoustic feedback of the agent's own recent TTS output.

    Deliberately conservative on short utterances so a brief human STOP/command (e.g. "stop")
    can never be misclassified as self-echo of an assistant sentence (e.g. "Should I stop?").
    """
    a, b = bare_alnum(heard), bare_alnum(last_spoken)
    if not a or not b:
        return False
    if a == b and len(a) >= 4:
        return True
    if len(a) >= 8 and a in b and (len(a) / len(b)) >= 0.45:
        return True
    wa = set(tokenize_words(heard))
    wb = set(tokenize_words(last_spoken))
    return len(wa) >= 3 and (len(wa & wb) / len(wa)) >= 0.85 and (len(a) / max(1, len(b))) >= 0.40


def is_masked_password(now: str, want: str) -> bool:
    """Return True when an input field displays only mask bullets for non-bullet text."""
    return bool(now) and all(ch in _MASK_CHARS for ch in now) and not all(ch in _MASK_CHARS for ch in want)


def has_cjk(text: str) -> bool:
    """Return True if text contains any CJK ideograph or kana/hangul character."""
    return any(_is_cjk(ch) for ch in (text or ""))


def count_cjk(text: str) -> int:
    return sum(1 for ch in (text or "") if _is_cjk(ch))


def is_meaningful_label(text: str) -> bool:
    """True when an on-screen label carries real words (not purely digits/dates/punctuation)."""
    s = (text or "").strip()
    if not (2 <= len(s) <= 32):
        return False
    return any(ch.isalpha() for ch in s)


def extract_numbers(text: str) -> list[float]:
    """Extract all signed decimal numbers from a string without regexes."""
    out: list[float] = []
    s = str(text or "")
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch.isdigit() or (ch == "-" and i + 1 < n and s[i + 1].isdigit()):
            j = i + 1
            seen_dot = False
            while j < n:
                cj = s[j]
                if cj.isdigit():
                    j += 1
                elif cj == "." and not seen_dot and j + 1 < n and s[j + 1].isdigit():
                    seen_dot = True
                    j += 1
                else:
                    break
            try:
                out.append(float(s[i:j]))
            except ValueError:
                pass
            i = j
        else:
            i += 1
    return out


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences across Chinese/English punctuation and line breaks."""
    s = (text or "").strip()
    if not s:
        return []
    parts: list[str] = []
    buf: list[str] = []
    n = len(s)
    for i, ch in enumerate(s):
        if ch == "\n":
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf.clear()
            continue
        buf.append(ch)
        if ch in _SENTENCE_END:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf.clear()
        elif ch == "." and (i + 1 == n or s[i + 1].isspace()):
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf.clear()
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def aloud(text: str, most: int = 110) -> str:
    """Select concise whole-sentence prefix for spoken TTS; full text stays in the UI card."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    parts = split_sentences(cleaned)
    ascii_letters = sum(1 for ch in cleaned if "a" <= ch.lower() <= "z")
    english = ascii_letters > len(cleaned) / 2
    limit = most * 3 if english else most
    out = ""
    for piece in parts:
        if out and len(out) + len(piece) > limit:
            return out + (" The rest is in the bar." if english else " ...")
        if len(piece) > limit:
            cut = max(piece.rfind(c, 0, limit) for c in ",:; ")
            return piece[: cut if cut > 20 else limit] + (
                ". The rest is in the bar." if english else "..."
            )
        if not out:
            out = piece
        else:
            sep = " " if english else ("" if out[-1] in _SENTENCE_END else "\n")
            out += sep + piece
    return out


def is_unreachable_error(exc: BaseException | str) -> bool:
    """True when a model/network call failed at transport level (offline, DNS, refused, local-network block)."""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError, socket.gaierror, OSError)):
        return True
    msg = (exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}").lower()
    return any(marker in msg for marker in _TRANSPORT_ERROR_MARKERS)


def is_auth_or_quota_error(error: str | None) -> bool:
    """True when a service actively rejected requests (HTTP 4xx or quota exhausted)."""
    low = (error or "").lower()
    if "quota" in low:
        return True
    idx = low.find("http 4")
    if idx >= 0 and idx + 7 <= len(low):
        code = low[idx + 5 : idx + 8]
        return len(code) == 3 and code.isdigit()
    return False


def strip_code_fences(text: str) -> str:
    """Extract content from a markdown fenced block if present, else return stripped text."""
    s = (text or "").strip()
    if not s.startswith("```"):
        return s
    first_nl = s.find("\n")
    body = s[first_nl + 1 :] if first_nl >= 0 else s[3:]
    end = body.rfind("```")
    if end >= 0:
        body = body[:end]
    return body.strip()


def trim_trailing_punct(text: str) -> str:
    return (text or "").strip().rstrip(_TRAILING_PUNCT)


def safe_str(val: Any) -> str:
    return "" if val is None else str(val)
