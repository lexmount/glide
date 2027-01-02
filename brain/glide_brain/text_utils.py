"""Pure-Python, zero-regex text, echo-detection, and error-classification utilities."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import socket
import unicodedata
from typing import Any

import httpx


class OversizedInt:
    """Bounded marker for JSON integers exceeding safe digit limits (avoids int-str DoS while preserving object structure)."""

    __slots__ = ("raw",)

    def __init__(self, raw: str) -> None:
        self.raw = raw[:64]

    def __repr__(self) -> str:
        return f"OversizedInt({self.raw!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OversizedInt) and self.raw == other.raw

    def __hash__(self) -> int:
        return hash(("OversizedInt", self.raw))


def safe_json_loads(raw: str | bytes) -> Any:
    """Decode JSON without raising ValueError on >4300-digit integers, tagging oversized ints as OversizedInt."""
    def _parse_int(s: str) -> int | OversizedInt:
        if len(s) > 32:
            return OversizedInt(s)
        return int(s)

    return json.loads(raw, parse_int=_parse_int)

_SENTENCE_END = frozenset("\u3002\uff01\uff1f!?\uff1b;")
_TRAILING_PUNCT = " \t\r\n.!\uff01?\uff1f,\uff0c\u3002~\uff5e\u2026;\uff1b:\uff1a"
_MASK_BULLETS = frozenset("\u2022\u25cf\u2219")
_MASK_CHARS = _MASK_BULLETS | frozenset("*")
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


_PRIMARY_PASTE_MODS = frozenset({
    "cmd", "command", "primary", "meta", "meta_l", "meta_r", "super", "super_l", "super_r",
    "win", "ctrl", "ctrl_l", "ctrl_r", "control", "control_l", "control_r",
})
_SHIFT_MODS = frozenset({"shift", "shift_l", "shift_r"})
_ALT_MODS = frozenset({"alt", "alt_l", "alt_r", "option", "opt", "iso_level3_shift"})
_ALL_KEY_MODS = _PRIMARY_PASTE_MODS | _SHIFT_MODS | _ALT_MODS
_PASTE_INSERT_KEYS = frozenset({"insert", "ins", "kp_insert", "keypad_insert", "numpad_insert"})
_SUBMIT_MAIN_KEYS = frozenset({"return", "enter", "kp_enter", "numpad_enter", "keypad_enter"})
SUBMIT_HOLD_KEYS = _SUBMIT_MAIN_KEYS
DISALLOWED_HOLD_KEYS = _SUBMIT_MAIN_KEYS | frozenset({
    "escape", "esc", "tab", "iso_left_tab", "kp_tab",
    "backspace", "bs", "delete", "del", "forwarddelete",
    "kp_delete", "keypad_delete", "numpad_delete",
})
_MAX_INT64 = (1 << 63) - 1


def parse_element_id(raw: Any, *, field: str = "id", allow_str: bool = True) -> tuple[int | None, str | None]:
    """Strictly parse a non-negative 64-bit signed integer element ID (ASCII digits only)."""
    if isinstance(raw, bool) or raw is None:
        return None, f"invalid element {field}: {raw!r}"
    if isinstance(raw, int):
        val = raw
    elif allow_str and isinstance(raw, str):
        s = raw.strip(" \t")
        if not s or len(s) > 19 or not all("0" <= ch <= "9" for ch in s):
            return None, f"invalid element {field}: {raw!r}"
        val = int(s)
    else:
        return None, f"invalid element {field}: {raw!r}"
    if val < 0 or val > _MAX_INT64:
        return None, f"invalid element {field}: {raw!r}"
    return val, None


_QUIT_CMD_MODS = frozenset({
    "cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r", "primary",
})
_LINUX_QUIT_MODS = _QUIT_CMD_MODS | frozenset({
    "ctrl", "ctrl_l", "ctrl_r", "control", "control_l", "control_r", "lctrl", "rctrl",
})
_CANONICAL_HOLD_KEY_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "lctrl": "ctrl",
    "rctrl": "ctrl",
    "command": "cmd",
    "cmd_l": "cmd",
    "cmd_r": "cmd",
    "command_l": "cmd",
    "command_r": "cmd",
    "primary": "cmd",
    "super_l": "cmd",
    "super_r": "cmd",
    "super": "cmd",
    "win": "cmd",
    "meta": "cmd",
    "meta_l": "cmd",
    "meta_r": "cmd",
    "option": "alt",
    "opt": "alt",
    "alt_l": "alt",
    "alt_r": "alt",
    "option_l": "alt",
    "option_r": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
    "enter": "return",
    "kp_enter": "kp_enter",
    "keypad_enter": "kp_enter",
    "numpad_enter": "kp_enter",
    "esc": "escape",
    "del": "delete",
    "bs": "backspace",
    "ins": "insert",
    "kp_insert": "insert",
    "keypad_insert": "insert",
    "numpad_insert": "insert",
    "spacebar": "space",
    "pgup": "page_up",
    "pageup": "page_up",
    "page_up": "page_up",
    "prior": "page_up",
    "pgdn": "page_down",
    "pagedown": "page_down",
    "page_down": "page_down",
    "next": "page_down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "arrowdown": "down",
    ",": "comma",
    ".": "period",
    "dot": "period",
    "/": "slash",
    ";": "semicolon",
    "-": "minus",
    "dash": "minus",
    "=": "equal",
    "equals": "equal",
    "[": "bracketleft",
    "]": "bracketright",
    "'": "apostrophe",
    "quote": "apostrophe",
    "\\": "backslash",
    "`": "grave",
    "backtick": "grave",
    "+": "plus",
    " ": "space",
}
_LINUX_HOLD_KEY_OVERRIDES: dict[str, str] = {
    "cmd": "ctrl",
    "command": "ctrl",
    "cmd_l": "ctrl",
    "cmd_r": "ctrl",
    "command_l": "ctrl",
    "command_r": "ctrl",
    "primary": "ctrl",
    "super": "super",
    "super_l": "super",
    "super_r": "super",
    "win": "super",
    "meta": "super",
    "meta_l": "super",
    "meta_r": "super",
}


def canonical_hold_key(key: str, *, is_linux: bool = False) -> str:
    """Canonical lowercase key name collapsing platform-equivalent modifier and key aliases."""
    if key == " ":
        return "space"
    low = str(key or "").strip(" \t").lower()
    if is_linux and low in _LINUX_HOLD_KEY_OVERRIDES:
        return _LINUX_HOLD_KEY_OVERRIDES[low]
    return _CANONICAL_HOLD_KEY_ALIASES.get(low, low)


def canonical_int_hint(raw: Any, *, min_val: int = -300, max_val: int = 300) -> int | None:
    """Return the exact integer value represented by a rejected numeric string or whole float (e.g. '3' or 3.0)."""
    if type(raw) is bool or raw is None:
        return None
    if type(raw) is int:
        return raw if min_val <= raw <= max_val else None
    if type(raw) is float:
        if math.isfinite(raw) and raw.is_integer():
            iv = int(raw)
            return iv if min_val <= iv <= max_val else None
        return None
    if isinstance(raw, str):
        s = raw.strip(" \t")
        if not s or len(s) > 64:
            return None
        try:
            dv = Decimal(s)
        except InvalidOperation:
            return None
        if not dv.is_finite() or dv < min_val or dv > max_val:
            return None
        if dv == dv.to_integral_value():
            return int(dv)
    return None


def has_url_scheme(s: str) -> bool:
    """True for absolute URIs with a valid RFC 3986 scheme (including `https://`, `about:blank`, `data:...`, `file:...`)."""
    raw = str(s or "").strip()
    colon = raw.find(":")
    if colon <= 0:
        return False
    scheme = raw[:colon]
    if not scheme[0].isalpha():
        return False
    return all(ch.isalnum() or ch in "+-." for ch in scheme[1:])


def parse_strict_int(
    raw: Any,
    *,
    field: str = "dy",
    min_val: int = -300,
    max_val: int = 300,
) -> tuple[int | None, str | None]:
    """Strictly parse an exact integer (rejecting None, bool, float, and string inputs)."""
    if type(raw) is not int:
        return None, f"invalid {field} (expected integer): {raw!r}"
    if raw < min_val or raw > max_val:
        return None, f"{field} out of range [{min_val}, {max_val}]: {raw!r}"
    return raw, None


def is_quit_combo(combo: str, *, linux_quit: bool = False) -> bool:
    """True for app-quit shortcuts regardless of modifier alias or spacing around '+'."""
    if not combo:
        return False
    parts = [p.strip(" \t") for p in combo.lower().split("+")]
    if not parts or any(not p for p in parts):
        return False
    mods = {p for p in parts if p in _ALL_KEY_MODS}
    mains = [p for p in parts if p not in _ALL_KEY_MODS]
    q_mods = _LINUX_QUIT_MODS if linux_quit else _QUIT_CMD_MODS
    return mains == ["q"] and bool(mods & q_mods)


def is_quit_hold(keys: Any, prev_held: Any = (), *, linux_quit: bool = False) -> bool:
    """True when holding `keys` (combined with `prev_held`) activates a quit chord."""
    cur = {str(k).strip(" \t").lower() for k in (keys or ()) if str(k).strip(" \t")}
    prev = {str(k).strip(" \t").lower() for k in (prev_held or ()) if str(k).strip(" \t")}
    eff = cur | prev
    q_mods = _LINUX_QUIT_MODS if linux_quit else _QUIT_CMD_MODS
    return "q" in eff and bool(eff & q_mods)


def key_triggers_quit_with_held(combo: str, held_keys: Any, *, linux_quit: bool = False) -> bool:
    """True when pressing `combo` while `held_keys` are down activates a quit chord."""
    if is_quit_combo(combo, linux_quit=linux_quit):
        return True
    if not combo or not held_keys:
        return False
    parts = [p.strip(" \t") for p in combo.lower().split("+")]
    if not parts or any(not p for p in parts):
        return False
    mods = {p for p in parts if p in _ALL_KEY_MODS}
    mains = [p for p in parts if p not in _ALL_KEY_MODS]
    held_low = {str(k).strip(" \t").lower() for k in held_keys if str(k).strip(" \t")}
    eff_mods = mods | (held_low & _ALL_KEY_MODS)
    eff_mains = set(mains) | (held_low - _ALL_KEY_MODS)
    q_mods = _LINUX_QUIT_MODS if linux_quit else _QUIT_CMD_MODS
    return "q" in eff_mains and bool(eff_mods & q_mods)


def text_triggers_quit_with_held(text: str, held_keys: Any, *, linux_quit: bool = False) -> bool:
    """True when typing `text` while a quit modifier is held can trigger Cmd/Ctrl+Q."""
    if not text or not held_keys:
        return False
    held_low = {str(k).strip(" \t").lower() for k in held_keys if str(k).strip(" \t")}
    q_mods = _LINUX_QUIT_MODS if linux_quit else _QUIT_CMD_MODS
    if not (held_low & q_mods):
        return False
    return "q" in str(text).lower()


def _canonical_combo_str(raw_combo: str, *, is_linux: bool = False) -> str:
    s = str(raw_combo or "").strip(" \t")
    if not s:
        return ""
    if s == "+":
        return "plus"
    raw_parts = s.split("+")
    parts: list[str] = []
    i = 0
    while i < len(raw_parts):
        tok = raw_parts[i].strip(" \t").lower()
        if not tok:
            if i + 1 < len(raw_parts) and raw_parts[i + 1].strip(" \t") == "":
                parts.append("plus")
                i += 2
                continue
            return s.lower()
        parts.append(tok)
        i += 1
    mods = sorted({canonical_hold_key(p, is_linux=is_linux) for p in parts if p in _ALL_KEY_MODS})
    mains = [canonical_hold_key(p, is_linux=is_linux) for p in parts if p not in _ALL_KEY_MODS]
    return "+".join(mods + mains)


_CANON_NUM_KEYS = frozenset({
    "x", "y", "x1", "y1", "x2", "y2", "from_x", "from_y", "to_x", "to_y",
    "start_x", "start_y", "end_x", "end_y", "dy", "dx", "times", "duration_ms", "ms", "id", "to_id",
})


def _canon_num_val(v: Any) -> Any:
    if type(v) is float and math.isfinite(v):
        if v == 0.0:
            return 0
        if v.is_integer():
            return int(v)
        return v
    return v


def canonical_call_signature(call_name: str, raw_args: Any, *, is_linux: bool = False) -> str:
    """Canonical semantic signature for anonymous tool calls, normalizing formatting, aliases, and defaults."""
    name_s = str(call_name or "").strip().lower()
    if isinstance(raw_args, str):
        try:
            parsed = safe_json_loads(raw_args)
            canon_args: Any = parsed
        except ValueError:
            canon_args = raw_args.strip()
    else:
        canon_args = raw_args
    if isinstance(canon_args, dict):
        norm_d = dict(canon_args)
        if name_s == "key":
            if isinstance(norm_d.get("combo"), str):
                norm_d["combo"] = _canonical_combo_str(norm_d["combo"], is_linux=is_linux)
            if "times" not in norm_d:
                norm_d["times"] = 1
        elif name_s == "hold_keys":
            if isinstance(norm_d.get("keys"), list) and all(isinstance(k, str) for k in norm_d["keys"]):
                norm_d["keys"] = sorted({canonical_hold_key(k, is_linux=is_linux) for k in norm_d["keys"] if (k == " " or k.strip(" \t"))})
            if "duration_ms" not in norm_d:
                norm_d["duration_ms"] = 0
        # Canonicalize boolean flags (including 0/1 numeric & string "true"/"false" -> bool) and strip default False!
        for def_bool_k in ("irreversible", "replace", "enter", "double", "right", "hold", "keystrokes", "keys"):
            if def_bool_k in norm_d:
                bv = norm_d[def_bool_k]
                if type(bv) is int and bv in (0, 1):
                    norm_d[def_bool_k] = bool(bv)
                elif type(bv) is float and bv in (0.0, 1.0):
                    norm_d[def_bool_k] = bool(int(bv))
                elif isinstance(bv, str):
                    bl = bv.strip().lower()
                    if bl in ("true", "1", "yes"):
                        norm_d[def_bool_k] = True
                    elif bl in ("false", "0", "no", ""):
                        norm_d[def_bool_k] = False
                if norm_d.get(def_bool_k) is False:
                    norm_d.pop(def_bool_k, None)
        for num_k in _CANON_NUM_KEYS:
            if num_k in norm_d:
                norm_d[num_k] = _canon_num_val(norm_d[num_k])
        for pt_k in ("path", "points", "now", "to"):
            if isinstance(norm_d.get(pt_k), list):
                norm_d[pt_k] = [
                    [_canon_num_val(c) for c in item] if isinstance(item, list) else _canon_num_val(item)
                    for item in norm_d[pt_k]
                ]
        canon_args = norm_d
    return json.dumps(
        [name_s, canon_args],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def hint_repeat_count(raw_hint: str, *, default: int = 1, max_val: int = 20) -> int:
    """Extract an integer `times` repeat count from a truncated JSON fragment without regexes."""
    if not raw_hint or not isinstance(raw_hint, str):
        return default
    unesc = _unescape_json_fragment(raw_hint)
    low = unesc.lower()
    idx = 0
    best = default
    while True:
        pos = low.find('"times"', idx)
        if pos < 0:
            break
        j = pos + 7
        n = len(low)
        while j < n and low[j] in " \t\r\n:":
            j += 1
        if j < n and low[j] in ('"', "'"):
            j += 1
            while j < n and low[j] in " \t":
                j += 1
        if j < n and low[j] == "+":
            j += 1
        k = j
        while k < n and low[k].isdigit():
            k += 1
        if k > j:
            if k - j > 9:
                best = max(best, max_val + 1)
            else:
                try:
                    v = int(low[j:k])
                    if v > max_val:
                        best = max(best, max_val + 1)
                    elif v >= 1:
                        best = max(best, v)
                except ValueError:
                    pass
        idx = pos + 7
    return best


def _unescape_json_fragment(raw: str) -> str:
    """Decode JSON string escapes (\\t, \\uXXXX, etc.) in a truncated fragment without regexes."""
    out: list[str] = []
    i = 0
    n = len(raw)
    simple = {"t": "\t", "n": "\n", "r": "\r", "b": "\b", "f": "\f", '"': '"', "\\": "\\", "/": "/"}
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in simple:
                out.append(simple[nxt])
                i += 2
                continue
            if nxt == "u" and i + 6 <= n:
                hex_part = raw[i + 2 : i + 6]
                if all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def hint_looks_like_submit_combo(raw_hint: str) -> bool:
    """Zero-regex detector for submit/Return shortcuts inside raw or JSON-escaped truncated argument hints."""
    if not raw_hint:
        return False
    low = _unescape_json_fragment(str(raw_hint)).lower()
    return any(tok in low for tok in ("return", "enter", "kp_enter", "keypad_enter", "numpad_enter"))


def hint_looks_like_paste_combo(raw_hint: str, held_keys: Any = ()) -> bool:
    """Zero-regex detector for recognizable paste shortcuts inside truncated JSON/argument hints."""
    if not raw_hint:
        return False
    low = _unescape_json_fragment(str(raw_hint)).lower()
    held_low = {str(k).strip(" \t").lower() for k in (held_keys or ()) if str(k).strip(" \t")}
    held_mods = held_low & _ALL_KEY_MODS
    # Extract contiguous runs of shortcut characters (letters, digits, '_', '+', spaces/tabs)
    # and normalize whitespace around '+' so 'ctrl + v', 'control_l+v', 'ctrl+v+return', 'shift+kp_insert+enter' all match.
    buf: list[str] = []
    segs: list[str] = []
    for ch in low:
        if ch.isalnum() or ch in ("_", "+", " ", "\t", "-"):
            buf.append(ch)
        else:
            if buf:
                segs.append("".join(buf))
                buf.clear()
    if buf:
        segs.append("".join(buf))
    for seg in segs:
        if "+" in seg:
            parts = [p.strip(" \t") for p in seg.split("+")]
            cleaned: list[str] = []
            for idx, part in enumerate(parts):
                toks = part.split()
                if not toks:
                    continue
                if idx == 0:
                    cleaned.append(toks[-1])
                elif idx == len(parts) - 1:
                    cleaned.append(toks[0])
                else:
                    cleaned.extend(toks)
            if not cleaned:
                continue
            mods = {p for p in cleaned if p in _ALL_KEY_MODS} | held_mods
            mains = [p for p in cleaned if p not in _ALL_KEY_MODS]
            if "v" in mains and bool(mods & _PRIMARY_PASTE_MODS):
                return True
            if any(m in _PASTE_INSERT_KEYS for m in mains) and bool(mods & _SHIFT_MODS):
                return True
        elif held_mods:
            toks = [t for t in seg.split() if t]
            if (held_mods & _PRIMARY_PASTE_MODS) and "v" in toks:
                return True
            if (held_mods & _SHIFT_MODS) and any(t in _PASTE_INSERT_KEYS for t in toks):
                return True
    return False


def has_ambiguous_scope_guard(
    pid: int,
    app: str,
    unverified_by_pid: dict[int, dict[str, Any]] | None,
    unverified_by_app: dict[str, dict[str, Any]] | None,
    verified_by_pid: dict[int, dict[str, Any]] | None,
    verified_by_app: dict[str, dict[str, Any]] | None,
) -> bool:
    """True when scope identity is incomplete (`pid==0` or empty `app`) while another target holds a guard."""
    app_low = (app or "").strip().lower()
    up = unverified_by_pid if isinstance(unverified_by_pid, dict) else {}
    ua = unverified_by_app if isinstance(unverified_by_app, dict) else {}
    vp = verified_by_pid if isinstance(verified_by_pid, dict) else {}
    va = verified_by_app if isinstance(verified_by_app, dict) else {}
    if int(pid or 0) == 0:
        if up or vp:
            return True
        if any(k != app_low for k in ua):
            return True
        if any(k != app_low for k in va):
            return True
        return False
    if not app_low:
        if ua or va:
            return True
    return False


def text_triggers_paste_with_held(text: str, held_keys: Any) -> bool:
    """True when typing `text` while a primary paste modifier is held can trigger clipboard paste."""
    if not text or not held_keys:
        return False
    held_mods = {
        str(k).strip(" \t").lower()
        for k in held_keys
        if str(k).strip(" \t").lower() in _ALL_KEY_MODS
    }
    if not (held_mods & _PRIMARY_PASTE_MODS):
        return False
    return "v" in str(text).lower()


def resolve_scoped_target(
    pid: int,
    app: str,
    by_pid: dict[int, dict[str, Any]] | None,
    zero_by_app: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Resolve active paste-lock / verified-target across PID, PID-0 app-name, and unbound cold scopes.

    - Positive `pid` matches its own `by_pid[pid]`, a PID-0 entry for the same app, or an unbound
      `zero_by_app[""]` entry, without cross-contaminating a different positive PID of the same app.
    - Zero `pid` matches `zero_by_app[app]`, ANY positive-PID entry in `by_pid` belonging to `app`,
      or an unbound `zero_by_app[""]` entry.
    """
    app_low = (app or "").strip().lower()
    bp = by_pid if isinstance(by_pid, dict) else {}
    zb = zero_by_app if isinstance(zero_by_app, dict) else {}
    if pid > 0:
        if pid in bp:
            return bp[pid]
        if app_low and app_low in zb:
            return zb[app_low]
        if "" in zb:
            return zb[""]
        return None
    if app_low and app_low in zb:
        return zb[app_low]
    if app_low:
        for entry in bp.values():
            if isinstance(entry, dict) and str(entry.get("app") or "").strip().lower() == app_low:
                return entry
    if "" in zb:
        return zb[""]
    return None


def record_scoped_target(
    pid: int,
    app: str,
    entry: dict[str, Any],
    by_pid: dict[int, dict[str, Any]],
    zero_by_app: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Store a paste-lock / verified-target entry in the PID or PID-0/unbound table."""
    app_low = (app or "").strip().lower()
    stamped = {**entry, "pid": int(pid or 0), "app": app_low}
    if int(pid or 0) > 0:
        by_pid[int(pid)] = stamped
    else:
        zero_by_app[app_low] = stamped
    return stamped


def clear_scoped_target(
    pid: int,
    app: str,
    by_pid: dict[int, dict[str, Any]] | None,
    zero_by_app: dict[str, dict[str, Any]] | None,
    *,
    clear_unbound: bool = False,
) -> None:
    """Clear only the exact matching PID / PID-0 scope without disturbing ambiguous or sibling instances.

    A positive PID `p > 0` clears ONLY `by_pid[p]` — never an ambiguous `zero_by_app[app]` or
    unbound `zero_by_app[""]` lock that may belong to another same-named instance!
    """
    app_low = (app or "").strip().lower()
    if int(pid or 0) > 0:
        if isinstance(by_pid, dict):
            by_pid.pop(int(pid), None)
    else:
        if isinstance(zero_by_app, dict):
            zero_by_app.pop(app_low, None)
            if clear_unbound and not app_low:
                zero_by_app.pop("", None)


def has_disallowed_key_whitespace(combo: str) -> bool:
    """True when a key combo contains CR/LF, NBSP, vertical tab, zero-width, or control characters."""
    for ch in str(combo or ""):
        cp = ord(ch)
        if cp < 32 and ch != "\t":
            return True
        if ch.isspace() and ch not in (" ", "\t"):
            return True
        if cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            return True
    return False


def is_paste_combo(combo: str) -> bool:
    """True for paste key shortcuts (`cmd+v`, `command+v`, `ctrl+v`, `Control_L+v`, `primary+v`, `shift+insert`, etc.)."""
    if not combo:
        return False
    parts = [p.strip(" \t") for p in combo.lower().split("+")]
    if not parts or any(not p for p in parts):
        return False
    mods: set[str] = set()
    keys: list[str] = []
    for p in parts:
        if p in _ALL_KEY_MODS:
            mods.add(p)
        else:
            keys.append(p)
    if keys == ["v"] and bool(mods & _PRIMARY_PASTE_MODS):
        return True
    if len(keys) == 1 and keys[0] in _PASTE_INSERT_KEYS and bool(mods & _SHIFT_MODS):
        return True
    return False


def is_paste_with_held(combo: str, held_keys: Any) -> bool:
    """True when `combo` alone OR combined with currently held modifier keys triggers clipboard paste."""
    if is_paste_combo(combo):
        return True
    if not combo or not held_keys:
        return False
    held_mods = [
        str(k).strip(" \t").lower()
        for k in held_keys
        if str(k).strip(" \t").lower() in _ALL_KEY_MODS
    ]
    if not held_mods:
        return False
    return is_paste_combo("+".join([*held_mods, str(combo).strip(" \t").lower()]))


def is_paste_hold(new_keys: Any, prev_held: Any = ()) -> bool:
    """True when `new_keys` alone OR combined with `prev_held` engages a paste chord (`ctrl/cmd+v` or `shift+insert`)."""
    if not new_keys:
        return False
    new_set = {str(k).strip(" \t").lower() for k in new_keys if str(k).strip(" \t")}
    if not new_set:
        return False
    prev_set = {str(k).strip(" \t").lower() for k in (prev_held or ()) if str(k).strip(" \t")}
    eff_set = new_set | prev_set
    if ("v" in new_set and bool(eff_set & _PRIMARY_PASTE_MODS)) or (bool(new_set & _PRIMARY_PASTE_MODS) and "v" in eff_set):
        return True
    if (bool(new_set & _PASTE_INSERT_KEYS) and bool(eff_set & _SHIFT_MODS)) or (bool(new_set & _SHIFT_MODS) and bool(eff_set & _PASTE_INSERT_KEYS)):
        return True
    return False


def parse_positive_int(
    raw: Any,
    *,
    present: bool,
    default: int = 1,
    min_val: int = 1,
    max_val: int = 100,
    field: str = "times",
) -> tuple[int | None, str | None]:
    """Strictly parse a positive integer count; rejects `None`, booleans, non-integers, and out-of-range values."""
    if not present:
        return default, None
    if isinstance(raw, bool) or raw is None:
        return None, f"invalid {field}: {raw!r} (must be integer {min_val}..{max_val})"
    if isinstance(raw, int):
        val = raw
    else:
        return None, f"invalid {field}: {raw!r} (must be integer {min_val}..{max_val})"
    if val < min_val or val > max_val:
        return None, f"invalid {field}: {val} (must be between {min_val} and {max_val})"
    return val, None


def is_submit_combo(combo: str) -> bool:
    """True for Return/Enter submission shortcuts (exact ASCII space/tab parity with Swift Input.key)."""
    if not combo:
        return False
    parts = [p.strip(" \t") for p in combo.lower().split("+")]
    if not parts or any(not p for p in parts):
        return False
    mods: set[str] = set()
    keys: list[str] = []
    for p in parts:
        if p in _ALL_KEY_MODS:
            mods.add(p)
        else:
            keys.append(p)
    if len(keys) != 1 or keys[0] not in _SUBMIT_MAIN_KEYS:
        return False
    if mods & (_SHIFT_MODS | _ALT_MODS):
        return False
    return True


def is_non_submit_enter_combo(combo: str) -> bool:
    """True for valid non-submit newline combos such as `shift+enter` or `alt+return`."""
    if not combo:
        return False
    parts = [p.strip(" \t") for p in combo.lower().split("+")]
    if not parts or any(not p for p in parts):
        return False
    mods: set[str] = set()
    keys: list[str] = []
    for p in parts:
        if p in _ALL_KEY_MODS:
            mods.add(p)
        else:
            keys.append(p)
    return len(keys) == 1 and keys[0] in _SUBMIT_MAIN_KEYS and bool(mods & (_SHIFT_MODS | _ALT_MODS))


def looks_like_submit_combo(combo: str) -> bool:
    """True for valid submit combos OR malformed Return/Enter attempts (excluding valid `shift+enter`/`alt+enter`)."""
    if not combo:
        return False
    if is_submit_combo(combo):
        return True
    if is_non_submit_enter_combo(combo):
        return False
    low = combo.strip().lower()
    return ("return" in low) or ("enter" in low)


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


def is_masked_password(now: str, want: str, *, secure: bool | None = None) -> bool:
    """Return True only when a genuine secure password field displays equal-length mask glyphs."""
    if secure is False or not now or not want or len(now) != len(want):
        return False
    allowed = _MASK_CHARS if secure is True else _MASK_BULLETS
    return all(ch in allowed for ch in now) and not all(ch in allowed for ch in want)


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
    """Extract all signed decimal/scientific numbers from a string without regexes."""
    out: list[float] = []
    s = str(text or "")
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch.isdigit() or (ch in ("-", "+") and i + 1 < n and s[i + 1].isdigit()):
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
            # Consume scientific exponent (`1e2`, `1.5E-3`) as ONE number rather than two!
            if j < n and s[j] in ("e", "E"):
                ek = j + 1
                if ek < n and s[ek] in ("+", "-"):
                    ek += 1
                em = ek
                while em < n and s[em].isdigit():
                    em += 1
                if em > ek:
                    j = em
            try:
                fv = float(s[i:j])
                if math.isfinite(fv):
                    out.append(fv)
            except (ValueError, OverflowError):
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


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_EDITABLE_FIELD_ROLES = frozenset(
    {
        "TextField",
        "TextArea",
        "ComboBox",
        "SearchField",
        "AXTextField",
        "AXTextArea",
        "AXComboBox",
        "AXSearchField",
    }
)


def editable_element_ids(obs: dict | None) -> tuple[Any, ...]:
    """Return ordered element IDs for all editable text controls in `obs`."""
    if not isinstance(obs, dict):
        return ()
    out: list[Any] = []
    for el in obs.get("elements") or ():
        if el.get("id") is not None and str(el.get("role") or "") in _EDITABLE_FIELD_ROLES:
            out.append(el["id"])
    return tuple(out)


def editable_element_values(obs: dict | None) -> tuple[str, ...]:
    """Return observed string values for all editable text controls in `obs`."""
    if not isinstance(obs, dict):
        return ()
    out: list[str] = []
    for el in obs.get("elements") or ():
        if str(el.get("role") or "") in _EDITABLE_FIELD_ROLES and isinstance(el.get("value"), str):
            out.append(el["value"])
    return tuple(out)


def _is_unidentified_slot(k: Any) -> bool:
    return isinstance(k, tuple) and len(k) >= 1 and k[0] in ("init", "moved")


_CLAUSE_NEGATORS = frozenset(
    {
        "not",
        "never",
        "no",
        "dont",
        "don't",
        "without",
        "avoid",
        "forbid",
        "forbidden",
        "prohibit",
        "prohibited",
        "ban",
        "banned",
        "omit",
        "exclude",
    }
)


def _clause_tokens(text: str) -> list[str]:
    toks: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "'":
            cur.append(ch)
        elif cur:
            toks.append("".join(cur))
            cur = []
    if cur:
        toks.append("".join(cur))
    return toks


def _is_negated_clause(task_text: str, pos: int) -> bool:
    """True when the local clause immediately preceding `pos` negates or excludes the literal."""
    prefix = task_text[:pos]
    cut = max(prefix.rfind("."), prefix.rfind(";"), prefix.rfind("\n"), prefix.rfind("!"), prefix.rfind("?"))
    clause = prefix[cut + 1 :] if cut >= 0 else prefix
    # Reset negation across an affirmative contrastive comma clause (e.g., "Do not append X, but append Y"
    # or "Never use X, instead use Y"), while keeping comma-separated prohibition lists negated and treating
    # "instead of X" / "rather than X" as negating X.
    parts = clause.split(",")
    active = parts[0]
    for p in parts[1:]:
        ptoks = _clause_tokens(p)
        if ptoks and (
            ptoks[0] in ("but", "however", "only")
            or (ptoks[0] == "instead" and (len(ptoks) < 2 or ptoks[1] != "of"))
            or (ptoks[0] == "rather" and (len(ptoks) < 2 or ptoks[1] != "than"))
        ):
            active = p
        else:
            active = active + "," + p
    toks = _clause_tokens(active)
    if any(t in _CLAUSE_NEGATORS for t in toks):
        return True
    for i in range(len(toks) - 1):
        if (toks[i] == "instead" and toks[i + 1] == "of") or (toks[i] == "rather" and toks[i + 1] == "than"):
            return True
    return False


def _has_affirmative_quoted(task_text: str, literal: str) -> bool:
    """True when `literal` appears inside quotes in a non-negated clause of `task_text`."""
    if not literal:
        return False
    for q in ('"', "'"):
        needle = f"{q}{literal}{q}"
        start = 0
        while True:
            pos = task_text.find(needle, start)
            if pos < 0:
                break
            if not _is_negated_clause(task_text, pos):
                return True
            start = pos + 1
    return False


def _extract_allowed_tail(norm: str, req_seq: str, pend_list: list[str], task_text: str | None) -> str | None:
    """Return authorized extra trailing suffix after `req_seq` in `norm`, `""` for exact-only, or `None` if unauthorized."""
    if not req_seq:
        return ""
    idx = norm.rfind(req_seq)
    if idx < 0:
        return None
    tail = norm[idx + len(req_seq) :]
    if not tail:
        return ""
    if req_seq in tail or any(p and p in tail for p in pend_list):
        return None
    if task_text is None:
        return tail
    exact_pref = norm[: idx + len(req_seq)]
    # If the exact base+pending string (without `tail`) is itself affirmatively quoted as the
    # target in `task_text`, no extra trailing suffix is authorized.
    if _has_affirmative_quoted(task_text, exact_pref):
        return None
    # Require explicit affirmative (non-negated) quoted literal authorization of the full target
    # or compound suffix so prose, punctuation, and quoted prohibitions never authorize extra text.
    if _has_affirmative_quoted(task_text, norm) or _has_affirmative_quoted(task_text, req_seq + tail):
        return tail
    return None


def _has_independent_repeat(
    task_text: str | None,
    norm: str,
    run_len: int,
    obs_vals: tuple[str, ...],
) -> bool:
    """True when `task_text` affirmatively requires `run_len + 1` NEW copies of `norm`, accounting for pre-existing suffixes."""
    if task_text is None:
        return True
    if not norm or (norm * (run_len + 1)) not in task_text:
        return False
    suffix_info: list[tuple[str, int]] = []
    for raw_v in obs_vals:
        if not isinstance(raw_v, str):
            continue
        v = raw_v.replace("\r\n", "\n").replace("\r", "\n")
        k_v = 0
        stem = v
        while stem.endswith(norm):
            k_v += 1
            stem = stem[: len(stem) - len(norm)]
        if k_v > 0:
            suffix_info.append((stem, k_v))
    n_len = len(norm)
    i = 0
    t_len = len(task_text)
    while i < t_len:
        pos = task_text.find(norm, i)
        if pos < 0:
            break
        # Measure the FULL maximal contiguous run of `norm` starting at `pos`.
        m = 1
        while task_text.startswith(norm, pos + m * n_len):
            m += 1
        end = pos + m * n_len
        i = end
        if m < run_len + 1:
            continue
        if _is_negated_clause(task_text, pos):
            continue
        prefix_before = task_text[:pos]
        matched_k = 0
        for stem, k_v in suffix_info:
            if stem and prefix_before.endswith(stem):
                matched_k = max(matched_k, k_v)
        if (m - matched_k) >= (run_len + 1):
            return True
    return False


def _slot_element_id(slot: Any) -> Any:
    """Extract the numeric element ID from either a 2-tuple `('id', eid)` or app-scoped 4-tuple `('id', pid, app, eid)`."""
    if isinstance(slot, tuple) and slot and slot[0] == "id":
        if len(slot) == 2:
            return slot[1]
        if len(slot) == 4:
            return slot[3]
    return None


def _slot_scope(slot: Any) -> tuple[int, str] | None:
    """Extract `(pid, app)` scope from an app-scoped slot tuple (or None for legacy unscoped slots)."""
    if isinstance(slot, tuple) and len(slot) >= 4 and slot[0] in ("id", "xy", "init", "moved"):
        if isinstance(slot[1], int) and isinstance(slot[2], str):
            return (slot[1], slot[2])
    return None


class FieldEditLedger:
    """Ordered per-target field-edit obligation ledger across retries and same-task updates."""

    def __init__(self) -> None:
        self.pending: dict[Any, list[tuple[str, bool]]] = {}
        self.composed_parts: dict[Any, list[str]] = {}
        self.composed: dict[Any, str] = {}
        self.composed_base: dict[Any, str] = {}
        self.append_seqs: dict[Any, list[tuple[int, str]]] = {}
        self._seq: int = 0
        self.last_val: dict[Any, str] = {}
        self.slot_to_tok: dict[Any, Any] = {}
        self._last_append_preblocked: dict[Any, str] = {}
        self._unidentified_satisfied: dict[Any, set[Any]] = {}
        self._unidentified_scope: dict[Any, set[Any]] = {}
        self._unidentified_expected: dict[Any, dict[Any, tuple[str | None, str | None, str]]] = {}
        self._completed_targets: dict[Any, tuple[str | None, str | None, str]] = {}
        self._reopened_sha: dict[Any, str] = {}
        self._initial_base: dict[Any, str] = {}
        self._native_anchored: set[Any] = set()
        self._damaged_base: set[Any] = set()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def clone(self) -> FieldEditLedger:
        out = FieldEditLedger()
        out.pending = {k: list(v) for k, v in self.pending.items()}
        out.composed_parts = {k: list(v) for k, v in self.composed_parts.items()}
        out.composed = dict(self.composed)
        out.composed_base = dict(self.composed_base)
        out.append_seqs = {k: list(v) for k, v in self.append_seqs.items()}
        out._seq = self._seq
        out.last_val = dict(self.last_val)
        out.slot_to_tok = dict(self.slot_to_tok)
        out._last_append_preblocked = dict(self._last_append_preblocked)
        out._unidentified_satisfied = {k: set(v) for k, v in self._unidentified_satisfied.items()}
        out._unidentified_scope = {k: set(v) for k, v in self._unidentified_scope.items()}
        out._unidentified_expected = {k: dict(v) for k, v in self._unidentified_expected.items()}
        out._completed_targets = dict(self._completed_targets)
        out._reopened_sha = dict(self._reopened_sha)
        out._initial_base = dict(self._initial_base)
        out._native_anchored = set(self._native_anchored)
        out._damaged_base = set(self._damaged_base)
        return out

    def _rebuild_composed(self, tgt: Any) -> None:
        if tgt not in self.composed_base:
            return
        base = self.composed_base[tgt]
        app_list = [t for _, t in self.append_seqs.get(tgt, [])]
        self._set_parts(tgt, [base, *app_list])

    def _merge_appends(self, a: list[tuple[int, str]], b: list[tuple[int, str]]) -> list[tuple[int, str]]:
        seen: set[int] = set()
        merged: list[tuple[int, str]] = []
        for sq, txt in sorted([*a, *b], key=lambda item: item[0]):
            if sq not in seen:
                seen.add(sq)
                merged.append((sq, txt))
        return merged

    def bind_slot(self, slot: Any, tgt: Any) -> None:
        if slot is not None and tgt is not None and slot != tgt:
            self.slot_to_tok[slot] = tgt
            if slot in self.pending:
                old_ops = self.pending.pop(slot)
                cur_ops = self.pending.get(tgt, [])
                merged = list(old_ops)
                for op in cur_ops:
                    if op not in merged:
                        merged.append(op)
                self.pending[tgt] = merged
            if slot in self.append_seqs:
                old_apps = self.append_seqs.pop(slot)
                self.append_seqs[tgt] = self._merge_appends(old_apps, self.append_seqs.get(tgt, []))
            old_base = self.composed_base.pop(slot, None)
            old_parts = self.composed_parts.pop(slot, None)
            self.composed.pop(slot, None)
            if old_base is not None:
                cur_base = self.composed_base.get(tgt)
                if cur_base is None or (cur_base.startswith("\x00") and not old_base.startswith("\x00")):
                    self.composed_base[tgt] = old_base
            elif old_parts is not None and tgt not in self.composed_base:
                self.composed_base[tgt] = old_parts[0]
            if tgt in self.composed_base:
                self._rebuild_composed(tgt)
            if slot in self.last_val:
                old_lv = self.last_val.pop(slot)
                self.last_val.setdefault(tgt, old_lv)
            if slot in self._last_append_preblocked:
                old_pb = self._last_append_preblocked.pop(slot)
                self._last_append_preblocked.setdefault(tgt, old_pb)
            if slot in self._native_anchored:
                self._native_anchored.discard(slot)
                self._native_anchored.add(tgt)
            if slot in self._damaged_base:
                self._damaged_base.discard(slot)
                self._damaged_base.add(tgt)
            if slot in self._initial_base:
                old_ib = self._initial_base.pop(slot)
                self._initial_base.setdefault(tgt, old_ib)
            if slot in self._completed_targets:
                old_ct = self._completed_targets.pop(slot)
                self._completed_targets.setdefault(tgt, old_ct)
            if slot in self._reopened_sha:
                old_rs = self._reopened_sha.pop(slot)
                self._reopened_sha.setdefault(tgt, old_rs)
            self._unidentified_satisfied.pop(slot, None)
            self._unidentified_scope.pop(slot, None)
            self._unidentified_expected.pop(slot, None)

    def resolve_target(self, slot: Any) -> Any:
        if slot in self.composed or slot in self.pending:
            return slot
        mapped = self.slot_to_tok.get(slot)
        if mapped is not None:
            return mapped
        return slot

    def candidate_targets(self, slot: Any) -> list[Any]:
        """Return the resolved target plus any unbound non-token obligation that could alias `slot`."""
        cands: list[Any] = [self.resolve_target(slot)]
        slot_kind = slot[0] if (isinstance(slot, tuple) and len(slot) >= 1) else None
        slot_scope = _slot_scope(slot)
        unbound_keys = list(dict.fromkeys([*self.pending.keys(), *self.composed.keys()]))
        for k in unbound_keys:
            if not (isinstance(k, tuple) and len(k) >= 1) or k[0] == "tok":
                continue
            if k in cands:
                continue
            # Never alias slots across two different applications!
            k_scope = _slot_scope(k)
            if slot_scope is not None and k_scope is not None and slot_scope != k_scope:
                continue
            # Two distinct explicit AX IDs refer to different elements; otherwise any unbound
            # pre-token obligation (`("init", ...)` or `("id", ...)` vs implicit focus) may alias `slot`.
            if slot_kind == "id" and k[0] == "id" and k != slot:
                continue
            cands.append(k)
        return cands

    def has_unresolved_for_slot(self, slot: Any) -> bool:
        return any(self.has_unresolved(c) for c in self.candidate_targets(slot))

    def _combined_for(self, targets: list[Any]) -> tuple[str | None, list[str], bool]:
        """Combine obligations across aliasing targets in strict creation order.

        Returns `(exact_composed_or_none, ordered_pending_appends, has_composed_lock)`.
        """
        known_base: str | None = None
        has_unknown_base = False
        ordered_appends: list[tuple[int, str]] = []
        seen_seq: set[int] = set()
        rep_only_base: str | None = None
        for k in targets:
            base = self.composed_base.get(k)
            if base is None and k in self.composed_parts:
                base = self.composed_parts[k][0]
            if base is not None:
                if base.startswith("\x00"):
                    has_unknown_base = True
                elif known_base is None:
                    known_base = base
            apps = self.append_seqs.get(k, [])
            if apps:
                for sq, txt in apps:
                    if sq not in seen_seq:
                        seen_seq.add(sq)
                        ordered_appends.append((sq, txt))
            else:
                ops = self.pending.get(k, [])
                rep_indices = [i for i, (_, rep) in enumerate(ops) if rep]
                if rep_indices:
                    last_rep_idx = rep_indices[-1]
                    if rep_only_base is None:
                        rep_only_base = ops[last_rep_idx][0]
                    for j, (t, rep) in enumerate(ops[last_rep_idx + 1 :]):
                        if not rep and t:
                            ordered_appends.append((10**9 + j, t))
                else:
                    for j, (t, rep) in enumerate(ops):
                        if not rep and t:
                            ordered_appends.append((10**9 + j, t))
        ordered_appends.sort(key=lambda item: item[0])
        app_texts = [t for _, t in ordered_appends]
        if known_base is not None:
            return known_base + "".join(app_texts), [], True
        if has_unknown_base:
            return None, app_texts, True
        if rep_only_base is not None:
            return rep_only_base + "".join(app_texts), [], True
        return None, app_texts, False

    def inline_submit_precheck(
        self,
        slot: Any,
        *,
        text: str = "",
        replace: bool = False,
        task_text: str | None = None,
        editable_ids: tuple[Any, ...] | None = None,
    ) -> tuple[bool, str | None, str | None]:
        """Check unresolved slot/unbound obligations before dispatching inline `type(..., enter=True)`.

        Returns `(blocked, expect_composed_value, expect_pending_appends)`.
        """
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        cands = self.candidate_targets(slot)
        slot_id = _slot_element_id(slot)
        for c in cands:
            if _is_unidentified_slot(c) and self.has_unresolved(c):
                scope = set(self._unidentified_scope.get(c, ())) | (set(editable_ids) if editable_ids else set())
                if len(scope) > 1:
                    sat = set(self._unidentified_satisfied.get(c, ()))
                    if slot_id is not None:
                        sat.add(slot_id)
                    if not scope.issubset(sat):
                        return True, None, None
        exp_comp, pend_list, has_comp = self._combined_for(cands)
        if has_comp:
            if exp_comp is None:
                return True, None, None
            return False, exp_comp, None
        if pend_list:
            if not replace:
                if any(c in self._damaged_base for c in cands):
                    return True, None, None
                if pend_list != [norm]:
                    return True, None, None
                return False, None, "".join(pend_list)
            req_seq = "".join(pend_list)
            if req_seq not in norm:
                return True, None, None
            if _extract_allowed_tail(norm, req_seq, pend_list, task_text) is None:
                return True, None, None
            return False, None, req_seq
        # Guard against later invalidating edits after a draft obligation was already satisfied.
        for c in cands:
            comp_rec = self._completed_targets.get(c)
            if comp_rec is None:
                continue
            exp_val, _exp_sha, req_seq = comp_rec
            if exp_val is not None:
                if replace:
                    if norm == exp_val:
                        return False, exp_val, None
                    if req_seq and norm.startswith(exp_val):
                        if _extract_allowed_tail(norm, req_seq, [req_seq], task_text) == norm[len(exp_val) :]:
                            return False, norm, None
                    return False, exp_val, None
                else:
                    if req_seq and _extract_allowed_tail(exp_val + norm, req_seq, [req_seq], task_text) == norm:
                        return False, None, None
                    return False, exp_val, None
        return False, None, None

    def native_submit_guards(
        self,
        *,
        slot: Any | None = None,
        text: str = "",
        replace: bool = False,
        is_inline: bool = False,
        task_text: str | None = None,
    ) -> dict[str, Any]:
        """Return token-keyed native guards combining token and aliasing unbound obligations."""
        out: dict[str, Any] = {}
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        unbound_for_slot = (
            [u for u in self.candidate_targets(slot) if not (isinstance(u, tuple) and u[0] == "tok")]
            if slot is not None
            else []
        )
        if is_inline and slot is not None:
            flat_cands = self.candidate_targets(slot)
            _, flat_pend_list, flat_has_comp = self._combined_for(flat_cands)
            if not flat_has_comp and flat_pend_list:
                flat_req = "".join(flat_pend_list)
                out["expect_pending_appends"] = flat_req
                out["expect_pending_last"] = flat_pend_list[-1]
                out["expect_pending_parts"] = list(flat_pend_list)
                if replace:
                    flat_tail = _extract_allowed_tail(norm, flat_req, flat_pend_list, task_text)
                    out["expect_pending_allowed_tail"] = flat_tail if flat_tail is not None else ""
        comp_by_tok: dict[str, str] = {}
        unres: list[int] = []
        pend_by_tok: dict[str, str] = {}
        pend_last_by_tok: dict[str, str] = {}
        pend_parts_by_tok: dict[str, list[str]] = {}
        pend_tail_by_tok: dict[str, str] = {}
        tok_keys = [
            k
            for k in dict.fromkeys([*self.pending.keys(), *self.composed.keys()])
            if isinstance(k, tuple) and len(k) == 2 and k[0] == "tok"
        ]
        for k in tok_keys:
            tok = int(k[1])
            tok_cands = [k, *[u for u in unbound_for_slot if u != k]]
            t_comp, t_pend_list, t_has_comp = self._combined_for(tok_cands)
            if not is_inline:
                if t_has_comp or t_pend_list:
                    unres.append(tok)
                if t_has_comp and t_comp is not None:
                    comp_by_tok[str(tok)] = t_comp
            else:
                if t_has_comp:
                    if t_comp is not None:
                        comp_by_tok[str(tok)] = t_comp
                    else:
                        unres.append(tok)
                elif t_pend_list:
                    req_seq = "".join(t_pend_list)
                    pend_by_tok[str(tok)] = req_seq
                    pend_last_by_tok[str(tok)] = t_pend_list[-1]
                    pend_parts_by_tok[str(tok)] = list(t_pend_list)
                    if not replace:
                        if t_pend_list != [norm] or k in self._damaged_base:
                            unres.append(tok)
                    else:
                        if req_seq not in norm:
                            pend_tail_by_tok[str(tok)] = ""
                            unres.append(tok)
                        else:
                            t_tail = _extract_allowed_tail(norm, req_seq, t_pend_list, task_text)
                            if t_tail is None:
                                pend_tail_by_tok[str(tok)] = ""
                                unres.append(tok)
                            else:
                                pend_tail_by_tok[str(tok)] = t_tail
        if is_inline:
            for k, (exp_val, _exp_sha, req_seq) in self._completed_targets.items():
                if not (isinstance(k, tuple) and len(k) == 2 and k[0] == "tok"):
                    continue
                tok = int(k[1])
                if str(tok) in comp_by_tok or str(tok) in pend_by_tok or tok in unres:
                    continue
                if exp_val is not None:
                    if replace:
                        valid_cont = (norm == exp_val) or (
                            bool(req_seq)
                            and norm.startswith(exp_val)
                            and _extract_allowed_tail(norm, req_seq, [req_seq], task_text) == norm[len(exp_val) :]
                        )
                    else:
                        valid_cont = bool(req_seq) and (
                            _extract_allowed_tail(exp_val + norm, req_seq, [req_seq], task_text) == norm
                        )
                    if not valid_cont:
                        comp_by_tok[str(tok)] = exp_val
                elif req_seq:
                    pend_by_tok[str(tok)] = req_seq
        if comp_by_tok:
            out["expect_composed_by_token"] = comp_by_tok
        if unres:
            out["unresolved_tokens"] = sorted(set(unres))
        if pend_by_tok:
            out["expect_pending_appends_by_token"] = pend_by_tok
        if pend_last_by_tok:
            out["expect_pending_last_by_token"] = pend_last_by_tok
        if pend_parts_by_tok:
            out["expect_pending_parts_by_token"] = pend_parts_by_tok
        if pend_tail_by_tok:
            out["expect_pending_allowed_tail_by_token"] = pend_tail_by_tok
        return out

    def _set_parts(self, tgt: Any, parts: list[str]) -> None:
        self.composed_parts[tgt] = parts
        self.composed[tgt] = "".join(parts)

    def _is_append_only_alias(self, k: Any) -> bool:
        """True when `k` holds ONLY non-replace append obligations (no `replace=True` requirement)."""
        ops = self.pending.get(k, [])
        if any(rep for _, rep in ops):
            return False
        if k in self.composed_base and not self.append_seqs.get(k):
            return False
        return bool(ops) or bool(self.append_seqs.get(k))

    def _anchor_pending_base(
        self,
        tgt: Any,
        before_norm: str,
        slot: Any | None = None,
        *,
        editable_ids: tuple[Any, ...] | None = None,
    ) -> None:
        """Lock the original pre-mutation baseline onto `tgt` (and any provable append-only alias)."""
        if tgt in self._native_anchored:
            return
        is_tok_tgt = isinstance(tgt, tuple) and len(tgt) == 2 and tgt[0] == "tok"
        if is_tok_tgt and slot is not None:
            for c in self.candidate_targets(slot):
                if c != tgt and self._is_append_only_alias(c):
                    if _is_unidentified_slot(c):
                        scope = set(self._unidentified_scope.get(c, ())) | (set(editable_ids) if editable_ids else set())
                        if len(scope) > 1:
                            continue
                    self.bind_slot(c, tgt)
        if tgt not in self.composed_base and self.append_seqs.get(tgt):
            self.composed_base[tgt] = before_norm
            self._rebuild_composed(tgt)

    def record_failure(
        self,
        tgt: Any,
        text: str,
        replace: bool,
        *,
        slot: Any | None = None,
        before_val: str | None = None,
        before_truncated: bool = False,
        obs_before_val: str | None = None,
        obs_before_vals: tuple[str, ...] | None = None,
        may_have_mutated: bool = False,
        guard_rejected: bool = False,
        task_text: str | None = None,
        editable_ids: tuple[Any, ...] | None = None,
    ) -> None:
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        before_norm = before_val.replace("\r\n", "\n").replace("\r", "\n") if (before_val is not None and not before_truncated) else None
        if before_norm is not None:
            self._initial_base.setdefault(tgt, before_norm)
        slot_id = _slot_element_id(slot)
        if _is_unidentified_slot(tgt) and editable_ids:
            self._unidentified_scope.setdefault(tgt, set()).update(editable_ids)
        if slot_id is not None and may_have_mutated:
            for sat in self._unidentified_satisfied.values():
                sat.discard(slot_id)
        if may_have_mutated:
            comp_rec = self._completed_targets.get(tgt)
            if comp_rec is not None and tgt not in self.composed:
                exp_val, exp_sha, _req_seq = comp_rec
                if exp_val is not None:
                    self.composed_base[tgt] = exp_val
                    self._rebuild_composed(tgt)
                else:
                    self.composed[tgt] = "\x00"
                    if exp_sha is not None:
                        self._reopened_sha[tgt] = exp_sha
        if replace:
            self._last_append_preblocked.pop(tgt, None)
            # Always anchor an unanchored pending append's original pre-edit baseline even when the
            # replacement repair fails or is rejected by the submit guard (so a damaged draft can
            # never become the next baseline!). For >400-char originals, mark native anchoring so
            # subsequent shorter drafts never overwrite the untruncated native baseline.
            if before_truncated and self.append_seqs.get(tgt) and tgt not in self.composed_base:
                self._native_anchored.add(tgt)
                if may_have_mutated:
                    self._damaged_base.add(tgt)
            elif before_norm is not None:
                self._anchor_pending_base(tgt, before_norm, slot=slot, editable_ids=editable_ids)
            if guard_rejected:
                return
            ops = self.pending.get(tgt, [])
            cur_comp = self.composed.get(tgt)
            if cur_comp is not None:
                # A failed repair replacement must NEVER overwrite an append-originated target
                # or duplicate a trailing suffix; allow extending ONLY a replace-originated target
                # with a strictly new non-repeating continuation.
                has_rep_origin = any(rep for _, rep in ops)
                last_part = self.composed_parts.get(tgt, [""])[-1]
                tail = norm[len(cur_comp) :] if (not cur_comp.startswith("\x00") and norm.startswith(cur_comp)) else ""
                if has_rep_origin and tail and (not last_part or not tail.startswith(last_part)):
                    if (norm, True) not in ops:
                        ops.append((norm, True))
                    self.composed_base[tgt] = norm
                    self.append_seqs.pop(tgt, None)
                    self._rebuild_composed(tgt)
                return
            if ops or self.append_seqs.get(tgt):
                return
            ops = self.pending.setdefault(tgt, [])
            if (norm, True) not in ops:
                ops.append((norm, True))
                self.composed_base[tgt] = norm
                self._rebuild_composed(tgt)
            return
        if not norm:
            return
        ops = self.pending.setdefault(tgt, [])
        # Deduplicate immediate retries of the same pending append:
        # - pre-blocked refusal -> execution attempt (`may_have_mutated=True`) is always a retry;
        # - two consecutive pre-blocked refusals of the same segment are treated as a retry UNLESS
        #   `task_text` explicitly requests `run_len + 1` NEW copies (accounting for pre-existing suffixes).
        same_as_prev_preblock = bool(
            ops
            and ops[-1] == (norm, False)
            and self._last_append_preblocked.get(tgt) == norm
        )
        run_len = 0
        if same_as_prev_preblock:
            for prev_txt, prev_rep in reversed(ops):
                if not prev_rep and prev_txt == norm:
                    run_len += 1
                else:
                    break
        cand_obs_vals: tuple[str, ...] = tuple(
            v
            for v in (
                *(obs_before_vals or ()),
                *((obs_before_val,) if obs_before_val is not None else ()),
                *((before_norm,) if before_norm is not None else ()),
            )
            if isinstance(v, str)
        )
        explicit_repeat_in_task = bool(
            same_as_prev_preblock
            and not may_have_mutated
            and _has_independent_repeat(task_text, norm, run_len, cand_obs_vals)
        )
        is_duplicate_retry = bool(same_as_prev_preblock and (may_have_mutated or not explicit_repeat_in_task))
        if is_duplicate_retry:
            if may_have_mutated:
                self._last_append_preblocked.pop(tgt, None)
        else:
            ops.append((norm, False))
            self.append_seqs.setdefault(tgt, []).append((self._next_seq(), norm))
            if not may_have_mutated:
                self._last_append_preblocked[tgt] = norm
            else:
                self._last_append_preblocked.pop(tgt, None)
        if tgt in self.composed_base:
            self._rebuild_composed(tgt)
            return
        if not is_duplicate_retry:
            rep_indices = [i for i, (_, rep) in enumerate(ops) if rep]
            if rep_indices:
                last_rep_idx = rep_indices[-1]
                self.composed_base[tgt] = ops[last_rep_idx][0]
                self._rebuild_composed(tgt)
                return
        base: str | None = None
        if before_norm is not None:
            base = before_norm
        elif tgt in self.last_val:
            base = self.last_val[tgt]
        elif obs_before_val is not None:
            base = obs_before_val.replace("\r\n", "\n").replace("\r", "\n")
        elif may_have_mutated:
            base = "\x00"
        if base is not None:
            self.composed_base[tgt] = base
            self._rebuild_composed(tgt)

    def record_success(
        self,
        tgt: Any,
        text: str,
        replace: bool,
        verified_val: str | None,
        *,
        slot: Any | None = None,
        full_replace_verified: bool = False,
        appended_end: bool | None = None,
        before_val: str | None = None,
        before_truncated: bool = False,
        before_unchanged: bool = False,
        before_sha256: str | None = None,
        value_sha256: str | None = None,
        pending_appends_satisfied: bool | None = None,
        is_submit: bool = False,
        task_text: str | None = None,
        editable_ids: tuple[Any, ...] | None = None,
    ) -> list[Any]:
        self._last_append_preblocked.pop(tgt, None)
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        before_norm = before_val.replace("\r\n", "\n").replace("\r", "\n") if before_val is not None else None
        prev_last = self.last_val.get(tgt)
        if verified_val is not None:
            cur: str | None = verified_val.replace("\r\n", "\n").replace("\r", "\n")
        elif replace and full_replace_verified:
            cur = norm
        elif not replace and appended_end is True and prev_last is not None:
            if before_sha256 is not None:
                prev_proved = before_sha256 == _sha256_hex(prev_last)
            elif before_norm is not None and not before_truncated:
                prev_proved = before_norm == prev_last
            else:
                prev_proved = False
            cand = prev_last + norm
            if prev_proved and value_sha256 is not None and value_sha256 == _sha256_hex(cand):
                cur = cand
            else:
                cur = None
        else:
            cur = None

        if cur is not None:
            self.last_val[tgt] = cur
        else:
            self.last_val.pop(tgt, None)

        if appended_end is True:
            is_end_append = True
        elif appended_end is False:
            is_end_append = False
        elif not replace and norm:
            if before_norm is not None and not before_truncated and cur is not None:
                is_end_append = cur == before_norm + norm
            elif before_sha256 is not None and cur is not None:
                is_end_append = cur.endswith(norm) and before_sha256 == _sha256_hex(cur[: len(cur) - len(norm)])
            else:
                is_end_append = cur is not None and cur.endswith(norm)
        else:
            is_end_append = False

        def _base_before() -> str:
            if before_norm is not None and not before_truncated:
                return before_norm
            if is_end_append and cur is not None and cur.endswith(norm):
                return cur[: len(cur) - len(norm)]
            if prev_last is not None:
                return prev_last
            return "\x00"

        ops = self.pending.get(tgt, [])
        has_pending_replace = any(rep for _, rep in ops)
        pending_appends = [t for t, rep in ops if not rep and t]
        first_pending_append = pending_appends[0] if pending_appends else None
        in_pending = (norm, replace) in ops

        if not replace and norm:
            if has_pending_replace and not in_pending:
                if not (cur is not None and self.composed.get(tgt, "").startswith(cur)):
                    if tgt not in self.composed_base:
                        stem = [t for t, rep in ops if rep][-1]
                        self.composed_base[tgt] = stem
                    self.append_seqs.setdefault(tgt, []).append((self._next_seq(), norm))
                    self._rebuild_composed(tgt)
            elif pending_appends:
                in_order_end = (
                    in_pending
                    and (not has_pending_replace)
                    and (first_pending_append == norm)
                    and is_end_append
                )
                if not in_order_end:
                    if tgt not in self.composed_base:
                        self.composed_base[tgt] = _base_before()
                        if not self.append_seqs.get(tgt):
                            self.append_seqs[tgt] = [(self._next_seq(), seg) for seg in pending_appends]
                        if not in_pending:
                            self.append_seqs[tgt].append((self._next_seq(), norm))
                        self._rebuild_composed(tgt)
                    elif not in_pending:
                        target_str = self.composed.get(tgt, "")
                        if cur is None or not target_str.startswith(cur):
                            self.append_seqs.setdefault(tgt, []).append((self._next_seq(), norm))
                            self._rebuild_composed(tgt)
                elif tgt not in self.composed_base and len(pending_appends) > 1:
                    self.composed_base[tgt] = _base_before()
                    if not self.append_seqs.get(tgt):
                        self.append_seqs[tgt] = [(self._next_seq(), seg) for seg in pending_appends]
                    self._rebuild_composed(tgt)
            elif tgt in self.composed_parts and not in_pending:
                parts = self.composed_parts[tgt]
                target_str = self.composed[tgt]
                if cur is None or not target_str.startswith(cur):
                    rem_idx = 1
                    acc = parts[0]
                    if cur is not None:
                        pre_cur = cur[: len(cur) - len(norm)] if (is_end_append and cur.endswith(norm)) else cur
                        if pre_cur.startswith(acc):
                            for p_seg in parts[1:]:
                                if pre_cur.startswith(acc + p_seg):
                                    acc += p_seg
                                    rem_idx += 1
                                else:
                                    break
                    if norm not in parts[rem_idx:]:
                        self.append_seqs.setdefault(tgt, []).append((self._next_seq(), norm))
                        self._rebuild_composed(tgt)

        cleared: list[Any] = []
        if before_norm is not None and not before_truncated:
            self._initial_base.setdefault(tgt, before_norm)
        satisfied_this_step: tuple[str | None, str | None, str] | None = None
        if in_pending:
            append_ok = (
                is_end_append
                and (not has_pending_replace)
                and (first_pending_append == norm)
                and (pending_appends_satisfied is not False)
                and (tgt not in self._damaged_base)
            )
            if replace or append_ok:
                ops.remove((norm, replace))
                if not replace and tgt not in self.composed_base:
                    apps_now = self.append_seqs.get(tgt, [])
                    for idx_a, (_, txt_a) in enumerate(apps_now):
                        if txt_a == norm:
                            apps_now.pop(idx_a)
                            break
                    if not apps_now:
                        self.append_seqs.pop(tgt, None)
                if not ops:
                    self.pending.pop(tgt, None)
                    cleared.append(tgt)
                    if not replace:
                        eff_sha = value_sha256 or (_sha256_hex(cur) if cur is not None else None)
                        satisfied_this_step = (cur, eff_sha, norm)

        is_tok_tgt = isinstance(tgt, tuple) and len(tgt) == 2 and tgt[0] == "tok"
        slot_id = _slot_element_id(slot)
        cands: list[Any] = [tgt]
        unid_cands: list[Any] = []
        if is_tok_tgt and slot is not None:
            for c in self.candidate_targets(slot):
                if c in cands:
                    continue
                if _is_unidentified_slot(c):
                    if editable_ids:
                        self._unidentified_scope.setdefault(c, set()).update(editable_ids)
                    scope = set(self._unidentified_scope.get(c, ())) | (set(editable_ids) if editable_ids else set())
                    if len(scope) > 1 or (len(scope) == 1 and slot_id is not None):
                        unid_cands.append(c)
                        continue
                # Never allow an edit on a different field to discharge an unbound `replace=True`
                # obligation (two fields may share the same replacement string); only include
                # unbound append-only aliases whose base + suffixes are proved together.
                if self._is_append_only_alias(c):
                    cands.append(c)

        if replace and (cur is not None or value_sha256 is not None or pending_appends_satisfied is True):
            comb_comp, comb_pend, comb_has_comp = self._combined_for(cands)
            if comb_has_comp and comb_comp is not None:
                matched_comb = (cur is not None and cur == comb_comp) or (
                    value_sha256 is not None and value_sha256 == _sha256_hex(comb_comp)
                )
                if matched_comb:
                    self.last_val[tgt] = comb_comp
                    req_from_parts = "".join(self.composed_parts.get(tgt, [])[1:]) if tgt in self.composed_parts else ""
                    satisfied_this_step = (comb_comp, _sha256_hex(comb_comp), req_from_parts)
                    for c in cands:
                        if c in self.composed or c in self.pending or c in self.composed_base or c in self.append_seqs:
                            self.clear_target(c)
                            if c not in cleared:
                                cleared.append(c)
            elif not comb_has_comp and comb_pend:
                req_seq = "".join(comb_pend)
                satisfied_now = False
                if pending_appends_satisfied is True:
                    satisfied_now = True
                elif pending_appends_satisfied is False or tgt in self._native_anchored:
                    satisfied_now = False
                elif cur is not None and before_norm is not None and not before_truncated:
                    pref = before_norm + req_seq
                    if req_seq and cur.startswith(pref):
                        tail = cur[len(pref) :]
                        if not tail:
                            satisfied_now = True
                        else:
                            allowed_tail = _extract_allowed_tail(cur, req_seq, comb_pend, task_text)
                            satisfied_now = allowed_tail is not None and tail == allowed_tail
                if satisfied_now:
                    eff_sha = value_sha256 or (_sha256_hex(cur) if cur is not None else None)
                    satisfied_this_step = (cur, eff_sha, req_seq)
                    for c in cands:
                        if c in self.pending or c in self.append_seqs or c in self._native_anchored or c in self._damaged_base:
                            self.clear_target(c)
                            if c not in cleared:
                                cleared.append(c)
                else:
                    if before_truncated and tgt not in self.composed_base:
                        self._native_anchored.add(tgt)
                        if cur is None or before_norm is None or cur != before_norm:
                            self._damaged_base.add(tgt)
                    elif before_norm is not None and not before_truncated:
                        # Damaged or overlong split replacement did not satisfy pending appends:
                        # anchor the original `before_norm` immediately so subsequent repairs or
                        # appends cannot treat the damaged draft as the baseline!
                        self._anchor_pending_base(tgt, before_norm, slot=slot, editable_ids=editable_ids)

        # Unidentified-origin obligations (`("init", 0)` / `("moved", N)`) cannot be discharged by
        # editing a single visible field when the failed focused field had no identity, nor by
        # appending to a damaged/already-updated field, nor can a later undo invalidate a completed
        # draft silently: verify against each token's initial baseline and preserve satisfaction
        # expectations (value + full-value SHA-256 digest) in `_completed_targets` through completion.
        orig_base = self._initial_base.get(tgt)
        if unid_cands and slot_id is not None:
            for uc in unid_cands:
                scope = set(self._unidentified_scope.get(uc, ())) | (set(editable_ids) if editable_ids else set())
                if not scope:
                    continue
                u_comp, u_pend, u_has_comp = self._combined_for([uc])
                uc_ok = False
                uc_exp_val: str | None = None
                uc_req_seq = "".join(u_pend) if u_pend else ""
                if u_has_comp and u_comp is not None and not u_comp.startswith("\x00"):
                    uc_ok = (cur is not None and cur == u_comp) or (
                        value_sha256 is not None and value_sha256 == _sha256_hex(u_comp)
                    )
                    uc_exp_val = u_comp
                elif not u_has_comp and u_pend:
                    u_req = "".join(u_pend)
                    if replace:
                        if orig_base is not None and cur is not None:
                            u_pref = orig_base + u_req
                            if cur == u_pref and pending_appends_satisfied is not False:
                                uc_ok = True
                                uc_exp_val = u_pref
                            elif u_req and cur.startswith(u_pref) and pending_appends_satisfied is not False:
                                u_tail = cur[len(u_pref) :]
                                u_allow = _extract_allowed_tail(cur, u_req, u_pend, task_text)
                                if u_allow is not None and u_tail == u_allow:
                                    uc_ok = True
                                    uc_exp_val = cur
                        elif pending_appends_satisfied is True:
                            uc_ok = True
                            uc_exp_val = cur
                    elif is_end_append and u_pend == [norm] and pending_appends_satisfied is not False:
                        if orig_base is not None and cur is not None:
                            uc_ok = cur == orig_base + u_req
                            uc_exp_val = orig_base + u_req
                        elif orig_base is None:
                            uc_ok = True
                            uc_exp_val = cur
                sat = self._unidentified_satisfied.setdefault(uc, set())
                exp_map = self._unidentified_expected.setdefault(uc, {})
                if uc_ok:
                    sat.add(slot_id)
                    eff_u_sha = value_sha256 or (_sha256_hex(uc_exp_val) if uc_exp_val is not None else None)
                    if uc_exp_val is not None or eff_u_sha is not None:
                        exp_map[tgt] = (uc_exp_val, eff_u_sha, uc_req_seq)
                    # Require at least 2 observed editable fields (all satisfied) to discharge an
                    # unidentified-origin obligation via explicit IDs; if only 1 field was ever
                    # exposed in AX while focusedElement() was absent, an unlisted field may remain.
                    if len(scope) > 1 and scope.issubset(sat):
                        for t_k, t_rec in exp_map.items():
                            self._completed_targets[t_k] = t_rec
                        self.clear_target(uc)
                        if uc not in cleared:
                            cleared.append(uc)
                else:
                    sat.discard(slot_id)

        target_str = self.composed.get(tgt)
        reopen_sha = self._reopened_sha.get(tgt)
        if target_str is not None:
            matched_composed = (
                (not target_str.startswith("\x00") and cur is not None and cur == target_str)
                or (not target_str.startswith("\x00") and value_sha256 is not None and value_sha256 == _sha256_hex(target_str))
                or (target_str.startswith("\x00") and reopen_sha is not None and value_sha256 is not None and value_sha256 == reopen_sha)
            )
            if matched_composed:
                if not target_str.startswith("\x00"):
                    self.last_val[tgt] = target_str
                eff_c_val = None if target_str.startswith("\x00") else target_str
                eff_c_sha = value_sha256 or (_sha256_hex(eff_c_val) if eff_c_val is not None else reopen_sha)
                prev_req = self._completed_targets.get(tgt, (None, None, ""))[2]
                satisfied_this_step = (eff_c_val, eff_c_sha, prev_req)
                self.clear_target(tgt)
                if tgt not in cleared:
                    cleared.append(tgt)

        # Record newly satisfied draft obligations for identified tokens, or re-verify already
        # satisfied obligations so a later undo, overwrite, or extra append re-opens the target
        # (including >400-char truncated fields verified via full-value SHA-256 digest!).
        if satisfied_this_step is not None:
            if is_submit:
                self._completed_targets.pop(tgt, None)
            elif not self.has_unresolved(tgt):
                s_val, s_sha, s_req = satisfied_this_step
                if s_val is not None or s_sha is not None:
                    self._completed_targets[tgt] = (s_val, s_sha, s_req)
        elif tgt in self._completed_targets and not self.has_unresolved(tgt):
            exp_val, exp_sha, req_seq = self._completed_targets[tgt]
            still_ok = False
            if exp_val is not None and cur is not None:
                if cur == exp_val:
                    still_ok = True
                elif req_seq and cur.startswith(exp_val):
                    if _extract_allowed_tail(cur, req_seq, [req_seq], task_text) == cur[len(exp_val) :]:
                        still_ok = True
                        self._completed_targets[tgt] = (cur, value_sha256 or _sha256_hex(cur), req_seq)
            elif exp_sha is not None and value_sha256 is not None:
                still_ok = (value_sha256 == exp_sha) and (pending_appends_satisfied is not False)
            elif pending_appends_satisfied is True:
                still_ok = True
            if still_ok:
                if is_submit:
                    self._completed_targets.pop(tgt, None)
            else:
                if exp_val is not None:
                    self.composed_base[tgt] = exp_val
                    self.append_seqs.pop(tgt, None)
                    self._rebuild_composed(tgt)
                else:
                    self.composed[tgt] = "\x00"
                    if exp_sha is not None:
                        self._reopened_sha[tgt] = exp_sha

        return cleared

    def clear_target(self, tgt: Any) -> None:
        self.pending.pop(tgt, None)
        self.composed.pop(tgt, None)
        self.composed_parts.pop(tgt, None)
        self.composed_base.pop(tgt, None)
        self.append_seqs.pop(tgt, None)
        self._last_append_preblocked.pop(tgt, None)
        self._unidentified_satisfied.pop(tgt, None)
        self._unidentified_scope.pop(tgt, None)
        self._unidentified_expected.pop(tgt, None)
        self._reopened_sha.pop(tgt, None)
        self._native_anchored.discard(tgt)
        self._damaged_base.discard(tgt)

    def clear_completed_for_slot(self, slot: Any) -> None:
        """Clear retained draft expectations once a field is cleanly submitted."""
        for c in self.candidate_targets(slot):
            self._completed_targets.pop(c, None)

    def has_completed_obligations(self) -> bool:
        return bool(self._completed_targets)

    def has_unresolved(self, tgt: Any | None = None) -> bool:
        if tgt is not None:
            return bool(self.pending.get(tgt)) or (tgt in self.composed)
        return any(self.pending.values()) or bool(self.composed)
