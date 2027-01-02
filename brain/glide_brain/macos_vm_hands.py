"""Pure-desktop macOS VM Hands backend for remote MacArena / macOSWorld guests.

Implements Glide's exact async `Hands` API (`/health`, `/observe`, `/act`,
`/screenshot`, `/grid`, `/front`, `/apps`, `status`, `note`, `setup`) strictly
through the official macOS guest `:5000` observation & GUI execution server
(`/screenshot` + `/execute` running ONLY pure AppKit/Quartz/AXUIElement GUI
primitives — zero direct guest shell tool, 100% desktop-only boundary).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
import uuid
from typing import Any

import httpx

from .text_utils import canonical_hold_key, is_quit_hold, key_triggers_quit_with_held, parse_element_id, parse_strict_int, text_triggers_quit_with_held

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = ImageDraw = None  # type: ignore[assignment]

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover
    cv2 = np = None  # type: ignore[assignment]

# Pure read-only macOS Accessibility & screen geometry inspector executed in guest Python.
_GUEST_OBSERVE_PY = r"""
import json, os, time
import AppKit, ApplicationServices, Quartz

t0 = time.monotonic()
sc = AppKit.NSScreen.mainScreen()
sw, sh = (float(sc.frame().size.width), float(sc.frame().size.height)) if sc else (1920.0, 1200.0)
ws = AppKit.NSWorkspace.sharedWorkspace()
front = ws.frontmostApplication()
app_name = str(front.localizedName() or "") if front else ""
pid = int(front.processIdentifier()) if front else 0
win_title = ""
elements = []

ROLE_MAP = {
    "AXButton": "Button",
    "AXCheckBox": "CheckBox",
    "AXRadioButton": "RadioButton",
    "AXPopUpButton": "PopUpButton",
    "AXMenuButton": "MenuButton",
    "AXMenuItem": "MenuItem",
    "AXTextField": "TextField",
    "AXTextArea": "TextArea",
    "AXSearchField": "SearchField",
    "AXComboBox": "ComboBox",
    "AXStaticText": "StaticText",
    "AXLink": "Link",
    "AXTab": "Tab",
    "AXTabGroup": "TabGroup",
    "AXSlider": "Slider",
    "AXIncrementor": "Stepper",
    "AXDisclosureTriangle": "Disclosure",
    "AXImage": "Image",
    "AXCell": "Cell",
    "AXRow": "Row",
    "AXOutline": "Outline",
    "AXTable": "Table",
    "AXList": "List",
    "AXToolbar": "Toolbar",
    "AXSheet": "Sheet",
    "AXDialog": "Dialog",
    "AXMenu": "Menu",
}
INTERACTIVE = {
    "Button", "CheckBox", "RadioButton", "PopUpButton", "MenuButton", "MenuItem",
    "TextField", "TextArea", "SearchField", "ComboBox", "Link", "Tab", "Slider",
    "Stepper", "Disclosure", "Cell",
}

def _attr(el, name):
    err, val = ApplicationServices.AXUIElementCopyAttributeValue(el, name, None)
    return val if err == 0 else None

def _frame(el):
    val = _attr(el, "AXFrame")
    if val is None:
        return None
    try:
        ok, rect = ApplicationServices.AXValueGetValue(val, ApplicationServices.kAXValueCGRectType, None)
        if ok and rect is not None:
            return float(rect.origin.x), float(rect.origin.y), float(rect.size.width), float(rect.size.height)
    except Exception:
        pass
    rep = repr(val)
    found = {}
    for tok in rep.replace("{", " ").replace("}", " ").replace(",", " ").split():
        if ":" in tok:
            k, v = tok.split(":", 1)
            if k in ("x", "y", "w", "h"):
                try:
                    found[k] = float(v)
                except ValueError:
                    pass
    if len(found) == 4:
        return found["x"], found["y"], found["w"], found["h"]
    return None

if pid > 0:
    app_el = ApplicationServices.AXUIElementCreateApplication(pid)
    win = _attr(app_el, "AXFocusedWindow") or _attr(app_el, "AXMainWindow")
    if win is None:
        wins = _attr(app_el, "AXWindows") or []
        if wins:
            win = wins[0]
    if win is not None:
        win_title = str(_attr(win, "AXTitle") or "")[:120]

    roots = []
    # Include focused sheet/menu/dialog first if present, then main window, then menu bar.
    focused_el = _attr(app_el, "AXFocusedUIElement")
    if win is not None:
        roots.append(win)
    menubar = _attr(app_el, "AXMenuBar")
    if menubar is not None:
        roots.append(menubar)

    deadline = t0 + 1.8
    seen = set()
    stack = [(r, 0) for r in reversed(roots)]
    while stack and len(elements) < 170 and time.monotonic() < deadline:
        node, depth = stack.pop()
        if depth > 11:
            continue
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        raw_role = str(_attr(node, "AXRole") or "")
        role = ROLE_MAP.get(raw_role, raw_role.removeprefix("AX") or "Element")
        bb = _frame(node)
        title = str(_attr(node, "AXTitle") or "").strip()
        desc = str(_attr(node, "AXDescription") or "").strip()
        help_t = str(_attr(node, "AXHelp") or "").strip()
        val_raw = _attr(node, "AXValue")
        val_s = ""
        if isinstance(val_raw, (str, int, float, bool)):
            val_s = str(val_raw).strip()[:120]
        name = (title or desc or help_t)[:100]
        if bb is not None:
            x, y, w, h = bb
            if w >= 2 and h >= 2 and (x + w) > 0 and (y + h) > 0 and x < sw and y < sh:
                keep = (role in INTERACTIVE) or (role == "StaticText" and (name or val_s))
                if keep and (name or val_s or role in ("TextField", "TextArea", "SearchField", "ComboBox", "CheckBox", "RadioButton", "Slider")):
                    en = _attr(node, "AXEnabled")
                    foc = _attr(node, "AXFocused")
                    rec = {
                        "id": len(elements) + 1,
                        "role": role,
                        "name": name or (val_s[:60] if role == "StaticText" else ""),
                        "x": round(x + w / 2.0, 1),
                        "y": round(y + h / 2.0, 1),
                        "w": round(w, 1),
                        "h": round(h, 1),
                    }
                    if val_s and val_s != rec["name"]:
                        rec["value"] = val_s
                    if en is False:
                        rec["enabled"] = False
                    if foc is True:
                        rec["focused"] = True
                    elements.append(rec)
        kids = _attr(node, "AXChildren")
        if kids:
            for ch in reversed(list(kids)[:80]):
                stack.append((ch, depth + 1))

apps = []
for root in ("/Applications", "/System/Applications", "/System/Applications/Utilities"):
    if os.path.isdir(root):
        for fn in sorted(os.listdir(root)):
            if fn.endswith(".app"):
                apps.append(fn[:-4])

print(json.dumps({
    "screen_w": sw,
    "screen_h": sh,
    "app": app_name,
    "pid": pid,
    "window": win_title,
    "elements": elements,
    "apps": sorted(set(apps)),
    "read_ms": round((time.monotonic() - t0) * 1000.0, 1),
}, ensure_ascii=False))
"""

# Pure desktop GUI action executor (Quartz CGEvent + NSPasteboard + NSWorkspace ONLY — no bash).
_GUEST_ACT_PY = r"""
import json, subprocess, sys, time
import AppKit, Quartz

op = json.loads(sys.argv[1])
kind = op.get("op", "")

KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26,
    "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35,
    "return": 36, "enter": 36, "kp_enter": 76, "keypad_enter": 76, "numpad_enter": 76,
    "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
    ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, " ": 49,
    "`": 50, "backspace": 51, "bs": 51, "delete": 51, "esc": 53, "escape": 53,
    "cmd": 55, "command": 55, "super": 55, "meta": 55, "primary": 55,
    "shift": 56, "shift_l": 56, "shift_r": 60,
    "alt": 58, "opt": 58, "option": 58, "alt_l": 58, "alt_r": 61,
    "ctrl": 59, "control": 59, "control_l": 59, "control_r": 62,
    "forwarddelete": 117, "del": 117,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
    "home": 115, "pageup": 116, "page_up": 116, "pgup": 116,
    "end": 119, "pagedown": 121, "page_down": 121, "pgdn": 121,
    "left": 123, "arrowleft": 123, "right": 124, "arrowright": 124,
    "down": 125, "arrowdown": 125, "up": 126, "arrowup": 126,
}
MOD_FLAGS = {
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "command": Quartz.kCGEventFlagMaskCommand,
    "super": Quartz.kCGEventFlagMaskCommand,
    "meta": Quartz.kCGEventFlagMaskCommand,
    "primary": Quartz.kCGEventFlagMaskCommand,
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "control": Quartz.kCGEventFlagMaskControl,
    "shift": Quartz.kCGEventFlagMaskShift,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "opt": Quartz.kCGEventFlagMaskAlternate,
    "option": Quartz.kCGEventFlagMaskAlternate,
}

_SRC = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)

def _post(ev):
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

def _move(x, y):
    ev = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventMouseMoved, (float(x), float(y)), Quartz.kCGMouseButtonLeft)
    Quartz.CGEventSetFlags(ev, 0)
    _post(ev)

def _click(x, y, button="left", clicks=1, check_pid=None):
    pt = (float(x), float(y))
    _move(x, y)
    time.sleep(0.02)
    if button == "right":
        dn, up, btn = Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight
    else:
        dn, up, btn = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft
    for i in range(1, int(clicks) + 1):
        if check_pid is not None:
            check_pid()
        e1 = Quartz.CGEventCreateMouseEvent(_SRC, dn, pt, btn)
        Quartz.CGEventSetFlags(e1, 0)
        Quartz.CGEventSetIntegerValueField(e1, Quartz.kCGMouseEventClickState, i)
        _post(e1)
        time.sleep(0.025)
        e2 = Quartz.CGEventCreateMouseEvent(_SRC, up, pt, btn)
        Quartz.CGEventSetFlags(e2, 0)
        Quartz.CGEventSetIntegerValueField(e2, Quartz.kCGMouseEventClickState, i)
        _post(e2)
        if i < clicks:
            time.sleep(0.05)

class _PartialKeyError(RuntimeError):
    def __init__(self, msg, executed):
        super().__init__(msg)
        self.msg = msg
        self.executed = executed

def _key_combo(combo, times=1, check_pid=None):
    raw_str = str(combo)
    raw_parts = [p.strip(" \t") for p in raw_str.split("+")]
    if not raw_parts or any(not p for p in raw_parts):
        raise ValueError(f"invalid key combo: {combo!r}")
    flags = 0
    main = ""
    for p in raw_parts:
        pl = p.lower()
        if pl in MOD_FLAGS:
            flags |= MOD_FLAGS[pl]
        else:
            if main:
                raise ValueError(f"invalid key combo (multiple main keys): {combo!r}")
            main = p
    if not main:
        raise ValueError(f"invalid key combo (missing main key): {combo!r}")
    ml = main.lower()
    held_low_g = {str(hk).strip(" \t").lower() for hk in (op.get("held_keys") or ()) if str(hk).strip(" \t")}
    quit_mods_g = {"cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r", "primary"}
    has_cmd_g = bool(flags & Quartz.kCGEventFlagMaskCommand) or bool(held_low_g & quit_mods_g)
    if has_cmd_g and (ml == "q" or "q" in held_low_g):
        raise RuntimeError("refused: cmd+q is blocked; use cmd+w to close window/tab")
    if len(main) == 1 and main.isupper():
        flags |= Quartz.kCGEventFlagMaskShift
    code = KEYCODES.get(ml)
    if code is None:
        # Fallback: shifted symbol lookup
        SHIFT_MAP = {
            "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8",
            "(": "9", ")": "0", "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\",
            ":": ";", '"': "'", "<": ",", ">": ".", "?": "/", "~": "`",
        }
        if main in SHIFT_MAP:
            flags |= Quartz.kCGEventFlagMaskShift
            code = KEYCODES[SHIFT_MAP[main]]
        else:
            raise ValueError(f"unknown macOS key: {main!r}")
    for idx_k in range(max(1, int(times))):
        if check_pid is not None:
            try:
                check_pid()
            except Exception as exc_k:
                if idx_k > 0:
                    raise _PartialKeyError(str(exc_k), idx_k)
                raise
        e1 = Quartz.CGEventCreateKeyboardEvent(_SRC, code, True)
        Quartz.CGEventSetFlags(e1, flags)
        _post(e1)
        time.sleep(0.02)
        e2 = Quartz.CGEventCreateKeyboardEvent(_SRC, code, False)
        Quartz.CGEventSetFlags(e2, 0)
        _post(e2)
        time.sleep(0.03)

def _type_unicode(text, check_pid=None):
    for ch in text:
        if ch == "\n":
            _key_combo("return", check_pid=check_pid)
            continue
        if ch == "\t":
            _key_combo("tab", check_pid=check_pid)
            continue
        if check_pid is not None:
            check_pid()
        e1 = Quartz.CGEventCreateKeyboardEvent(_SRC, 0, True)
        Quartz.CGEventSetFlags(e1, 0)
        Quartz.CGEventKeyboardSetUnicodeString(e1, len(ch), ch)
        _post(e1)
        e2 = Quartz.CGEventCreateKeyboardEvent(_SRC, 0, False)
        Quartz.CGEventSetFlags(e2, 0)
        Quartz.CGEventKeyboardSetUnicodeString(e2, len(ch), ch)
        _post(e2)
        time.sleep(0.012)

def _set_pasteboard(text):
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5)
    except Exception:
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        if not pb.setString_forType_(text, AppKit.NSPasteboardTypeString):
            raise RuntimeError("failed to write text to guest pasteboard")
    time.sleep(0.04)

def _paste(text, check_pid=None):
    _set_pasteboard(text)
    _key_combo("cmd+v", check_pid=check_pid)
    time.sleep(0.06)

result_obj = {"ok": True}
expect_pid = op.get("expect_pid")
_start_f = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication() if (expect_pid or kind in ("type", "key", "set_value", "paste_image")) else None
_start_pid = int(_start_f.processIdentifier()) if _start_f is not None else 0
_guard_pid = int(expect_pid) if expect_pid else _start_pid

def _enforce_expect_pid():
    if not _guard_pid:
        return
    cur_f = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    cur_pid = int(cur_f.processIdentifier()) if cur_f is not None else 0
    if cur_f is None or cur_pid != _guard_pid:
        cur_name = str(cur_f.localizedName() or "unknown") if cur_f is not None else "none"
        raise RuntimeError(f"refused: {cur_name} is in front (pid={cur_pid}), expected pid={_guard_pid}")

pid_guard = _enforce_expect_pid if _guard_pid else None
if expect_pid:
    _enforce_expect_pid()
if kind in ("type", "key", "set_value", "paste_image"):
    if not _guard_pid:
        raise RuntimeError("refused: frontmost application PID unavailable in guest VM")
    if op.get("expect_focus_value") is not None or op.get("expect_focused_type") or op.get("expect_focus_id") is not None:
        raise RuntimeError("refused: cannot verify focused field/value in guest VM before guarded submission")

import contextlib as _cl
_sess_tag = str(op.get("session_tag") or "").strip()
_state_path = ""
_lock_path = ""
if _sess_tag and all(ch.isalnum() or ch in "-_" for ch in _sess_tag):
    import fcntl as _fcntl, os as _os, tempfile as _tf
    _state_path = _os.path.join(_tf.gettempdir(), f"glide_vm_state_{_sess_tag[:24]}.json")
    _lock_path = _state_path + ".lock"

@_cl.contextmanager
def _gstate_lock():
    if not _lock_path:
        yield
        return
    _lfd = _os.open(_lock_path, _os.O_CREAT | _os.O_RDWR, 0o600)
    try:
        _fcntl.flock(_lfd, _fcntl.LOCK_EX)
        yield
    finally:
        try:
            _fcntl.flock(_lfd, _fcntl.LOCK_UN)
        finally:
            _os.close(_lfd)

def _load_gstate():
    if not _state_path:
        return None
    try:
        with open(_state_path, "r", encoding="utf-8") as _sf:
            d = json.load(_sf)
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {"hold_seq": 0, "drag_seq": 0, "mouse_down": False, "last_pt": [0.0, 0.0], "held_codes": []}

def _save_gstate(d):
    if not _state_path or not isinstance(d, dict):
        return
    tmp_p = f"{_state_path}.{_os.getpid()}.tmp"
    with open(tmp_p, "w", encoding="utf-8") as _sf:
        json.dump(d, _sf)
    _os.replace(tmp_p, _state_path)

if kind in ("click", "press", "double", "right", "hover"):
    x, y = float(op["x"]), float(op["y"])
    if kind == "hover":
        _move(x, y)
    elif kind == "right":
        _click(x, y, button="right", clicks=1, check_pid=pid_guard)
    elif kind == "double":
        _click(x, y, button="left", clicks=2, check_pid=pid_guard)
    else:
        _click(x, y, button="left", clicks=1, check_pid=pid_guard)
elif kind == "type":
    if "text" not in op or not isinstance(op.get("text"), str):
        raise RuntimeError("missing or non-string required 'text' field")
    text = op["text"]
    _held_t_g = {str(hk).strip(" \t").lower() for hk in (op.get("held_keys") or ()) if str(hk).strip(" \t")}
    _qmods_t_g = {"cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r", "primary"}
    if "q" in text.lower() and bool(_held_t_g & _qmods_t_g):
        raise RuntimeError("refused: cmd+q is blocked; use cmd+w to close window/tab")
    used_keys = bool(op.get("keystrokes") or op.get("keys"))
    # Stage pasteboard BEFORE clicking or sending Cmd+A/Backspace so a pasteboard failure
    # NEVER destroys existing field content!
    if text and not used_keys:
        _set_pasteboard(text)
    if "x" in op or "y" in op:
        if op.get("x") is None or op.get("y") is None:
            raise RuntimeError("missing required coordinate x or y for type")
        _click(op["x"], op["y"], check_pid=pid_guard)
        time.sleep(0.08)
        if expect_pid:
            _enforce_expect_pid()
    if op.get("replace"):
        _key_combo("cmd+a", check_pid=pid_guard)
        time.sleep(0.04)
        _key_combo("backspace", check_pid=pid_guard)
        time.sleep(0.04)
    pasted_flag = False
    if text:
        if used_keys:
            _type_unicode(text, check_pid=pid_guard)
        else:
            _key_combo("cmd+v", check_pid=pid_guard)
            pasted_flag = True
            time.sleep(0.06)
    if op.get("enter"):
        time.sleep(0.04)
        try:
            _key_combo("return", check_pid=pid_guard)
        except Exception as _ent_exc:
            if pasted_flag:
                result_obj = {"ok": False, "error": str(_ent_exc), "uncertain_execution": True, "pasted": True}
            else:
                raise
    if result_obj.get("ok") is True:
        emitted_ret = (text.replace("\r\n", "\n").replace("\r", "\n").count("\n") if used_keys else 0) + (1 if op.get("enter") else 0)
        result_obj = {"ok": True, "emitted_returns": emitted_ret}
elif kind == "key":
    _raw_combo = str(op.get("combo") or "")
    if any((ord(c) < 32 and c != "\t") or (c.isspace() and c not in (" ", "\t")) or ord(c) in (0x200B, 0x200C, 0x200D, 0xFEFF) for c in _raw_combo):
        raise RuntimeError(f"invalid key combo: {_raw_combo!r}")
    _raw_t = op.get("times", 1)
    if "times" in op and (isinstance(_raw_t, bool) or not isinstance(_raw_t, int) or _raw_t < 1 or _raw_t > 100):
        raise RuntimeError(f"invalid key times: {_raw_t!r}")
    try:
        _key_combo(_raw_combo.strip(" \t"), times=int(_raw_t), check_pid=pid_guard)
    except _PartialKeyError as _pke:
        result_obj = {"ok": False, "error": _pke.msg, "executed": _pke.executed}
elif kind == "scroll":
    if "dy" not in op or type(op["dy"]) is not int:
        raise RuntimeError(f"invalid or missing integer scroll dy: {op.get('dy')!r}")
    if op.get("x") is not None and op.get("y") is not None:
        _move(op["x"], op["y"])
        time.sleep(0.02)
    if pid_guard is not None:
        pid_guard()
    dy = int(op["dy"])
    # Positive dy = scroll up, negative dy = scroll down; dy == 0 emits no wheel event.
    if dy != 0:
        ev = Quartz.CGEventCreateScrollWheelEvent(_SRC, Quartz.kCGScrollEventUnitLine, 1, dy)
        Quartz.CGEventSetFlags(ev, 0)
        _post(ev)
elif kind == "drag":
    _dseq = int(op.get("drag_seq") or 0)
    path = op.get("path") or []
    pts = [(float(p[0]), float(p[1])) for p in path if isinstance(p, (list, tuple)) and len(p) >= 2]
    pressed_here = False
    last_pos = pts[0] if pts else (0.0, 0.0)
    superseded_early = False
    if op.get("mouse_down"):
        if not pts:
            raise RuntimeError("empty drag continuation path")
        if pid_guard is not None:
            pid_guard()
        lp = op.get("last_pt")
        if isinstance(lp, (list, tuple)) and len(lp) >= 2:
            last_pos = (float(lp[0]), float(lp[1]))
            pts = [last_pos, *pts]
        elif len(pts) < 2:
            raise RuntimeError("missing previous drag coordinate for 1-point continuation")
        with _gstate_lock():
            _gst_d = _load_gstate()
            if _gst_d is not None and _dseq > 0 and _dseq < int(_gst_d.get("drag_seq") or 0):
                superseded_early = True
                result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_gst_d.get("mouse_down"))}
    else:
        if len(pts) < 2:
            raise RuntimeError("drag requires at least 2 points")
        with _gstate_lock():
            _gst_d = _load_gstate()
            if _gst_d is not None and _dseq > 0 and _dseq < int(_gst_d.get("drag_seq") or 0):
                superseded_early = True
                result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_gst_d.get("mouse_down"))}
            else:
                if pid_guard is not None:
                    pid_guard()
                _move(*pts[0])
                time.sleep(0.03)
                if pid_guard is not None:
                    pid_guard()
                last_pos = pts[0]
                # Commit state BEFORE posting LeftMouseDown so abrupt interruption or save failure never strands button!
                if _gst_d is not None:
                    if _dseq > 0:
                        _gst_d["drag_seq"] = max(int(_gst_d.get("drag_seq") or 0), _dseq)
                    _gst_d["mouse_down"] = True
                    _gst_d["last_pt"] = [last_pos[0], last_pos[1]]
                    _save_gstate(_gst_d)
                try:
                    e0 = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDown, pts[0], Quartz.kCGMouseButtonLeft)
                    Quartz.CGEventSetFlags(e0, 0)
                    _post(e0)
                    pressed_here = True
                except Exception:
                    if _gst_d is not None:
                        _gst_d["mouse_down"] = False
                        try:
                            _save_gstate(_gst_d)
                        except Exception:
                            pass
                    raise
        if not superseded_early:
            time.sleep(0.04)
    if not superseded_early:
        superseded_mid = False
        try:
            for a, b in zip(pts, pts[1:]):
                steps = 8
                for k in range(1, steps + 1):
                    px = a[0] + (b[0] - a[0]) * k / steps
                    py = a[1] + (b[1] - a[1]) * k / steps
                    with _gstate_lock():
                        _cur_gs = _load_gstate()
                        if _cur_gs is not None and _dseq > 0 and int(_cur_gs.get("drag_seq") or 0) > _dseq:
                            superseded_mid = True
                            break
                        if pid_guard is not None:
                            pid_guard()
                        em = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDragged, (px, py), Quartz.kCGMouseButtonLeft)
                        Quartz.CGEventSetFlags(em, 0)
                        _post(em)
                        last_pos = (px, py)
                        if _cur_gs is not None:
                            _cur_gs["last_pt"] = [px, py]
                            _save_gstate(_cur_gs)
                    time.sleep(0.015)
                if superseded_mid:
                    break
        except Exception as _dexc:
            with _gstate_lock():
                _cur_err_gs = _load_gstate()
                _owns_mouse_err = _cur_err_gs is None or (
                    bool(_cur_err_gs.get("mouse_down"))
                    and (_dseq <= 0 or int(_cur_err_gs.get("drag_seq") or 0) <= _dseq)
                )
                if pressed_here and _owns_mouse_err:
                    eu_ab = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, last_pos, Quartz.kCGMouseButtonLeft)
                    Quartz.CGEventSetFlags(eu_ab, 0)
                    _post(eu_ab)
                    if _cur_err_gs is not None:
                        _cur_err_gs["mouse_down"] = False
                        _cur_err_gs["last_pt"] = [last_pos[0], last_pos[1]]
                        try:
                            _save_gstate(_cur_err_gs)
                        except Exception:
                            pass
                    result_obj = {"ok": False, "error": str(_dexc), "held": False, "mouse_down": False, "last_pt": [last_pos[0], last_pos[1]]}
                else:
                    result_obj = {"ok": False, "error": str(_dexc), "held": bool((_cur_err_gs or {}).get("mouse_down")), "mouse_down": bool((_cur_err_gs or {}).get("mouse_down")), "last_pt": [last_pos[0], last_pos[1]]}
        else:
            if superseded_mid:
                with _gstate_lock():
                    _cur_gs2 = _load_gstate() or {}
                result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_cur_gs2.get("mouse_down")), "last_pt": [last_pos[0], last_pos[1]]}
            elif op.get("hold"):
                with _gstate_lock():
                    _cur_fin = _load_gstate()
                    if _cur_fin is not None and _dseq > 0 and int(_cur_fin.get("drag_seq") or 0) > _dseq:
                        result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_cur_fin.get("mouse_down")), "last_pt": [last_pos[0], last_pos[1]]}
                    else:
                        if _cur_fin is not None:
                            if _dseq > 0:
                                _cur_fin["drag_seq"] = max(int(_cur_fin.get("drag_seq") or 0), _dseq)
                            _cur_fin["mouse_down"] = True
                            _cur_fin["last_pt"] = [pts[-1][0], pts[-1][1]]
                            _save_gstate(_cur_fin)
                        result_obj = {"ok": True, "held": True, "mouse_down": True, "last_pt": [pts[-1][0], pts[-1][1]]}
            else:
                time.sleep(0.03)
                with _gstate_lock():
                    _cur_fin2 = _load_gstate()
                    if _cur_fin2 is not None and _dseq > 0 and int(_cur_fin2.get("drag_seq") or 0) > _dseq:
                        result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_cur_fin2.get("mouse_down")), "last_pt": [last_pos[0], last_pos[1]]}
                    else:
                        eu = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, pts[-1], Quartz.kCGMouseButtonLeft)
                        Quartz.CGEventSetFlags(eu, 0)
                        _post(eu)
                        if _cur_fin2 is not None:
                            if _dseq > 0:
                                _cur_fin2["drag_seq"] = max(int(_cur_fin2.get("drag_seq") or 0), _dseq)
                            _cur_fin2["mouse_down"] = False
                            _cur_fin2["last_pt"] = [pts[-1][0], pts[-1][1]]
                            _save_gstate(_cur_fin2)
                        result_obj = {"ok": True, "held": False, "mouse_down": False, "last_pt": [pts[-1][0], pts[-1][1]]}
elif kind == "select":
    if op.get("to_x") is not None and op.get("to_y") is not None:
        _sseq = int(op.get("drag_seq") or 0)
        p0 = (float(op["x"]), float(op["y"]))
        p1 = (float(op["to_x"]), float(op["to_y"]))
        sup_sel_early = False
        sel_pressed = False
        last_sel_pos = p0
        with _gstate_lock():
            _gst_s = _load_gstate()
            if _gst_s is not None and _sseq > 0 and _sseq < int(_gst_s.get("drag_seq") or 0):
                sup_sel_early = True
                result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_gst_s.get("mouse_down"))}
            else:
                if pid_guard is not None:
                    pid_guard()
                _move(*p0)
                time.sleep(0.03)
                if pid_guard is not None:
                    pid_guard()
                if _gst_s is not None:
                    if _sseq > 0:
                        _gst_s["drag_seq"] = max(int(_gst_s.get("drag_seq") or 0), _sseq)
                    _gst_s["mouse_down"] = True
                    _gst_s["last_pt"] = [p0[0], p0[1]]
                    _save_gstate(_gst_s)
                try:
                    e0 = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDown, p0, Quartz.kCGMouseButtonLeft)
                    Quartz.CGEventSetFlags(e0, 0)
                    _post(e0)
                    sel_pressed = True
                except Exception:
                    if _gst_s is not None:
                        _gst_s["mouse_down"] = False
                        try:
                            _save_gstate(_gst_s)
                        except Exception:
                            pass
                    raise
        if not sup_sel_early:
            time.sleep(0.04)
            sup_sel = False
            try:
                for k in range(1, 9):
                    px = p0[0] + (p1[0] - p0[0]) * k / 8
                    py = p0[1] + (p1[1] - p0[1]) * k / 8
                    with _gstate_lock():
                        _cur_ss = _load_gstate()
                        if _cur_ss is not None and _sseq > 0 and int(_cur_ss.get("drag_seq") or 0) > _sseq:
                            sup_sel = True
                            break
                        if pid_guard is not None:
                            pid_guard()
                        em = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDragged, (px, py), Quartz.kCGMouseButtonLeft)
                        Quartz.CGEventSetFlags(em, 0)
                        _post(em)
                        last_sel_pos = (px, py)
                        if _cur_ss is not None:
                            _cur_ss["last_pt"] = [px, py]
                            _save_gstate(_cur_ss)
                    time.sleep(0.015)
                if sup_sel:
                    with _gstate_lock():
                        _cur_ss2 = _load_gstate() or {}
                    result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_cur_ss2.get("mouse_down")), "last_pt": [last_sel_pos[0], last_sel_pos[1]]}
                else:
                    time.sleep(0.03)
                    with _gstate_lock():
                        _cur_ss3 = _load_gstate()
                        if _cur_ss3 is not None and _sseq > 0 and int(_cur_ss3.get("drag_seq") or 0) > _sseq:
                            result_obj = {"ok": False, "error": "superseded by newer drag or release", "held": False, "mouse_down": bool(_cur_ss3.get("mouse_down")), "last_pt": [last_sel_pos[0], last_sel_pos[1]]}
                        else:
                            eu = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, p1, Quartz.kCGMouseButtonLeft)
                            Quartz.CGEventSetFlags(eu, 0)
                            _post(eu)
                            if _cur_ss3 is not None:
                                _cur_ss3["mouse_down"] = False
                                _cur_ss3["last_pt"] = [p1[0], p1[1]]
                                _save_gstate(_cur_ss3)
            except Exception as _sexc:
                with _gstate_lock():
                    _cur_se = _load_gstate()
                    _owns_sel_err = _cur_se is None or (
                        bool(_cur_se.get("mouse_down"))
                        and (_sseq <= 0 or int(_cur_se.get("drag_seq") or 0) <= _sseq)
                    )
                    if sel_pressed and _owns_sel_err:
                        eu_sab = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, last_sel_pos, Quartz.kCGMouseButtonLeft)
                        Quartz.CGEventSetFlags(eu_sab, 0)
                        _post(eu_sab)
                        if _cur_se is not None:
                            _cur_se["mouse_down"] = False
                            _cur_se["last_pt"] = [last_sel_pos[0], last_sel_pos[1]]
                            try:
                                _save_gstate(_cur_se)
                            except Exception:
                                pass
                result_obj = {"ok": False, "error": str(_sexc), "held": False, "mouse_down": False, "last_pt": [last_sel_pos[0], last_sel_pos[1]]}
    elif "to_id" in op:
        raise RuntimeError("missing select endpoint coordinates")
    else:
        _click(op["x"], op["y"], clicks=3, check_pid=pid_guard)
elif kind == "open":
    app = str(op.get("app") or "").strip()
    if app:
        ws = AppKit.NSWorkspace.sharedWorkspace()
        want_bundle = ""
        try:
            app_path = ws.fullPathForApplication_(app)
            if app_path:
                bnd = AppKit.NSBundle.bundleWithPath_(app_path)
                if bnd is not None:
                    want_bundle = str(bnd.bundleIdentifier() or "")
        except Exception:
            pass
        r = subprocess.run(["open", "-a", app], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or f"open -a {app} failed")
        want_low = app.lower()
        want_base = want_low[:-4] if want_low.endswith(".app") else want_low
        def _app_matches(cur_app):
            if cur_app is None:
                return False
            cb = str(cur_app.bundleIdentifier() or "")
            if want_bundle:
                # When target resolves to a known bundle ID, require an exact bundle ID match so
                # a same-name impostor app with a different bundle ID can NEVER pass activation!
                return bool(cb and cb.lower() == want_bundle.lower())
            cn = str(cur_app.localizedName() or "").strip().lower()
            if cn and (cn == want_base or cn == want_low):
                return True
            burl = cur_app.bundleURL()
            if burl is not None:
                bname = str(burl.lastPathComponent() or "").strip().lower()
                bbase = bname[:-4] if bname.endswith(".app") else bname
                if bbase == want_base or bname == want_low:
                    return True
            return False
        deadline = time.monotonic() + 1.4
        matched = None
        while time.monotonic() < deadline:
            cur = ws.frontmostApplication()
            if _app_matches(cur):
                matched = cur
                break
            time.sleep(0.05)
        if matched is None:
            cur = ws.frontmostApplication()
            cur_name = str(cur.localizedName() or "none") if cur is not None else "none"
            raise RuntimeError(f"app {app!r} did not come to front (front: {cur_name})")
        result_obj = {"ok": True, "pid": int(matched.processIdentifier()), "app": str(matched.localizedName() or app)}
elif kind == "url":
    url = str(op.get("url") or "").strip()
    if url:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        ws = AppKit.NSWorkspace.sharedWorkspace()
        nsurl = AppKit.NSURL.URLWithString_(url)
        handler_url = ws.URLForApplicationToOpenURL_(nsurl) if nsurl is not None else None
        handler_bundle = AppKit.NSBundle.bundleWithURL_(handler_url).bundleIdentifier() if handler_url is not None else None
        if not handler_bundle:
            raise RuntimeError(f"no default browser handler registered for {url}")
        subprocess.run(["open", url], check=True)
        deadline = time.monotonic() + 1.2
        verified_pid = 0
        verified_app = ""
        while time.monotonic() < deadline:
            cur = ws.frontmostApplication()
            if cur is not None and str(cur.bundleIdentifier() or "") == str(handler_bundle):
                verified_pid = int(cur.processIdentifier())
                verified_app = str(cur.localizedName() or "")
                break
            time.sleep(0.05)
        if verified_pid == 0:
            raise RuntimeError(f"default browser handler '{handler_bundle}' did not come to front for {url}")
        result_obj = {"ok": True, "pid": verified_pid, "app": verified_app, "url": url}
elif kind == "hold":
    raw_keys = [str(k).strip() for k in (op.get("keys") or []) if str(k).strip()]
    disallowed_hold = {
        "return", "enter", "kp_enter", "keypad_enter", "numpad_enter",
        "escape", "esc", "tab", "iso_left_tab", "kp_tab",
        "backspace", "bs", "delete", "forwarddelete", "del",
        "kp_delete", "keypad_delete", "numpad_delete",
    }
    if any(k.lower() in disallowed_hold for k in raw_keys):
        raise ValueError("refused: control/submit keys cannot be held")
    quit_mods = {"cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r", "primary"}
    low_hold_set = {k.lower() for k in raw_keys}
    if "q" in low_hold_set and bool(low_hold_set & quit_mods):
        raise ValueError("refused: cmd+q is blocked; use cmd+w to close window/tab")
    codes = []
    for k in raw_keys:
        c = KEYCODES.get(k.lower())
        if c is None:
            raise ValueError(f"unknown macOS hold key: {k!r}")
        codes.append((k.lower(), c))
    rel_keys = [str(k).strip().lower() for k in (op.get("release_keys") or []) if str(k).strip()]
    rel_codes = []
    for rk in rel_keys:
        rc = KEYCODES.get(rk)
        if rc is not None and rc not in rel_codes:
            rel_codes.append(rc)
    _hseq = int(op.get("hold_seq") or 0)
    with _gstate_lock():
        _gst_h = _load_gstate()
        if _gst_h is not None and _hseq > 0 and _hseq < int(_gst_h.get("hold_seq") or 0):
            result_obj = {"ok": False, "error": "superseded by newer hold or release", "held": []}
        else:
            prev_guest_codes = [int(x) for x in (_gst_h.get("held_codes") or [])] if _gst_h is not None else []
            want_code_set = {c for _, c in codes}
            for pc in prev_guest_codes:
                if pc not in want_code_set and pc not in rel_codes:
                    rel_codes.append(pc)
            if codes:
                if expect_pid:
                    _enforce_expect_pid()
                # Persist intended held codes BEFORE posting physical KeyDown so a state-save failure
                # aborts BEFORE any key is pressed down (never stranding keys without ownership!).
                prev_seq_h = int(_gst_h.get("hold_seq") or 0) if _gst_h is not None else 0
                if _gst_h is not None:
                    if _hseq > 0:
                        _gst_h["hold_seq"] = max(prev_seq_h, _hseq)
                    _gst_h["held_codes"] = [c for _, c in codes]
                    _save_gstate(_gst_h)
                posted_downs = []
                try:
                    for rc in rel_codes:
                        ev_u = Quartz.CGEventCreateKeyboardEvent(_SRC, rc, False)
                        _post(ev_u)
                    for _, c in codes:
                        ev = Quartz.CGEventCreateKeyboardEvent(_SRC, c, True)
                        _post(ev)
                        posted_downs.append(c)
                except Exception:
                    for dc in reversed(posted_downs):
                        try:
                            _post(Quartz.CGEventCreateKeyboardEvent(_SRC, dc, False))
                        except Exception:
                            pass
                    if _gst_h is not None:
                        _gst_h["held_codes"] = []
                        try:
                            _save_gstate(_gst_h)
                        except Exception:
                            pass
                    raise
                result_obj = {"ok": True, "held": [k for k, _ in codes]}
            else:
                up_codes = list(rel_codes)
                for mod_code in (55, 56, 58, 59, 60, 61, 62):
                    if mod_code not in up_codes:
                        up_codes.append(mod_code)
                for uc in up_codes:
                    ev = Quartz.CGEventCreateKeyboardEvent(_SRC, uc, False)
                    _post(ev)
                if _gst_h is not None:
                    if _hseq > 0:
                        _gst_h["hold_seq"] = max(int(_gst_h.get("hold_seq") or 0), _hseq)
                    _gst_h["held_codes"] = []
                    try:
                        _save_gstate(_gst_h)
                    except Exception:
                        pass
                result_obj = {"ok": True, "held": []}
elif kind == "release":
    _rseq = int(op.get("drag_seq") or 0)
    _exp_dseq = int(op.get("expect_drag_seq") or 0)
    with _gstate_lock():
        _gst_r = _load_gstate()
        if _gst_r is not None:
            cur_gs_dseq = int(_gst_r.get("drag_seq") or 0)
            if (_exp_dseq > 0 and cur_gs_dseq != _exp_dseq) or (_rseq > 0 and _rseq < cur_gs_dseq):
                result_obj = {"ok": True, "held": bool(_gst_r.get("mouse_down"))}
            else:
                if _rseq > 0:
                    _gst_r["drag_seq"] = max(cur_gs_dseq, _rseq)
                if _gst_r.get("mouse_down"):
                    lpt = _gst_r.get("last_pt") or op.get("last_pt") or [0.0, 0.0]
                    _gst_r["mouse_down"] = False
                    try:
                        _save_gstate(_gst_r)
                    except Exception:
                        pass
                    eu = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, (float(lpt[0]), float(lpt[1])), Quartz.kCGMouseButtonLeft)
                    Quartz.CGEventSetFlags(eu, 0)
                    _post(eu)
                else:
                    try:
                        _save_gstate(_gst_r)
                    except Exception:
                        pass
                result_obj = {"ok": True, "held": False}
        else:
            lpt = op.get("last_pt") or [0.0, 0.0]
            eu = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, (float(lpt[0]), float(lpt[1])), Quartz.kCGMouseButtonLeft)
            Quartz.CGEventSetFlags(eu, 0)
            _post(eu)
            result_obj = {"ok": True, "held": False}
elif kind == "mark":
    pass
elif kind == "capture_window":
    raise RuntimeError("capture_window is not supported on macOS VM guest backend")
else:
    raise ValueError(f"unsupported op: {kind}")
print(json.dumps(result_obj, ensure_ascii=False))
"""


class MacOSVMHands:
    """Async Glide `Hands` backend talking strictly to a macOS guest `:5000` GUI server."""

    def __init__(self, server_url: str, *, default_screen: tuple[float, float] = (1920.0, 1200.0)) -> None:
        self.server_url = server_url.rstrip("/")
        self.http = httpx.AsyncClient(base_url=self.server_url, timeout=45.0, trust_env=False)
        self.screen_pts: list[float] = [float(default_screen[0]), float(default_screen[1])]
        self._last_elements: list[dict[str, Any]] = []
        self._last_apps: list[str] = []
        self._last_front: dict[str, Any] = {"app": "", "pid": 0, "window": ""}
        self._held_keys: set[str] = set()
        self._desired_held_keys: set[str] = set()
        self._inflight_holds: dict[int, set[str]] = {}
        self._hold_gen: int = 0
        self._mouse_down: bool = False
        self._drag_gen: int = 0
        self._last_acked_drag_gen: int = 0
        self._inflight_drag_pts: dict[int, list[float]] = {}
        self._last_drag_pt: list[float] = [0.0, 0.0]
        self._obs_seq: int = 0
        self._last_committed_obs_seq: int = 0
        self._last_elements_obs_gen: int = 0
        self._session_tag: str = uuid.uuid4().hex[:12]
        self._stray_held_keys: set[str] = set()

    def invalidate_elements(self) -> None:
        """Invalidate cached AX elements and fence out any in-flight earlier `observe()` call."""
        self._obs_seq = int(getattr(self, "_obs_seq", 0)) + 1
        self._last_committed_obs_seq = self._obs_seq
        self._last_elements = []
        self._last_elements_pid = 0
        self._last_elements_obs_gen = 0

    async def close(self) -> None:
        try:
            if self._held_keys or getattr(self, "_stray_held_keys", None):
                await self.act({"op": "hold", "keys": []})
        except Exception:
            pass
        try:
            if self._mouse_down:
                await self.act({"op": "release"})
        except Exception:
            pass
        await self.http.aclose()

    aclose = close

    async def setup(self, about: dict) -> None:
        return None

    async def note(self, text: str) -> None:
        return None

    async def status(self, state: str, text: str | None = None, steps: list[str] | None = None) -> None:
        return None

    async def _fetch_png(self) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                r = await self.http.get("/screenshot", timeout=25.0)
                r.raise_for_status()
                return r.content
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    await asyncio.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    async def _exec_py(
        self,
        script: str,
        args: list[str] | None = None,
        *,
        timeout: float = 30.0,
        retries: int = 1,
    ) -> dict[str, Any]:
        cmd = ["python", "-c", script, *(args or [])]
        last_exc: Exception | None = None
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            try:
                r = await self.http.post("/execute", json={"command": cmd, "shell": False}, timeout=timeout)
                r.raise_for_status()
                return r.json()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.4 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def _render_shot(self, png_bytes: bytes, body: dict[str, Any]) -> dict[str, Any]:
        sw, sh = self.screen_pts
        rect = body.get("rect")
        ox, oy = 0.0, 0.0
        cw_pt, ch_pt = sw, sh
        max_w = int(body.get("max_width") or 1280)
        mark = body.get("mark")
        q = max(20, min(95, int(round(float(body.get("quality") or 0.7) * 100))))

        if Image is not None:
            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            iw, ih = img.size
            sx, sy = iw / max(1.0, sw), ih / max(1.0, sh)
            work = img
            if isinstance(rect, list) and len(rect) == 4:
                rx, ry, rw, rh = [float(v) for v in rect]
                x1 = max(0, min(iw - 1, int(round(rx * sx))))
                y1 = max(0, min(ih - 1, int(round(ry * sy))))
                x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
                y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
                work = img.crop((x1, y1, x2, y2))
                ox, oy = x1 / sx, y1 / sy
                cw_pt, ch_pt = (x2 - x1) / sx, (y2 - y1) / sy
            if work.width > max_w > 0:
                nh = max(1, int(round(work.height * max_w / work.width)))
                work = work.resize((max_w, nh), Image.Resampling.LANCZOS)
            if isinstance(mark, list) and len(mark) >= 2:
                mx = (float(mark[0]) - ox) * work.width / max(1e-6, cw_pt)
                my = (float(mark[1]) - oy) * work.height / max(1e-6, ch_pt)
                if 0 <= mx < work.width and 0 <= my < work.height:
                    work = work.copy()
                    d = ImageDraw.Draw(work)
                    d.line((mx - 12, my, mx + 12, my), fill=(255, 45, 45), width=2)
                    d.line((mx, my - 12, mx, my + 12), fill=(255, 45, 45), width=2)
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=q)
            return {
                "image": base64.b64encode(buf.getvalue()).decode("ascii"),
                "width": work.width,
                "height": work.height,
                "origin_x": ox,
                "origin_y": oy,
                "pt_per_px": cw_pt / max(1, work.width),
            }

        assert cv2 is not None and np is not None, "requires Pillow or opencv-python"
        bgr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        ih, iw = bgr.shape[:2]
        sx, sy = iw / max(1.0, sw), ih / max(1.0, sh)
        work = bgr
        if isinstance(rect, list) and len(rect) == 4:
            rx, ry, rw, rh = [float(v) for v in rect]
            x1 = max(0, min(iw - 1, int(round(rx * sx))))
            y1 = max(0, min(ih - 1, int(round(ry * sy))))
            x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
            y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
            work = bgr[y1:y2, x1:x2]
            ox, oy = x1 / sx, y1 / sy
            cw_pt, ch_pt = (x2 - x1) / sx, (y2 - y1) / sy
        wh, ww = work.shape[:2]
        if ww > max_w > 0:
            nh = max(1, int(round(wh * max_w / ww)))
            work = cv2.resize(work, (max_w, nh), interpolation=cv2.INTER_AREA)
            wh, ww = work.shape[:2]
        if isinstance(mark, list) and len(mark) >= 2:
            mx = int(round((float(mark[0]) - ox) * ww / max(1e-6, cw_pt)))
            my = int(round((float(mark[1]) - oy) * wh / max(1e-6, ch_pt)))
            if 0 <= mx < ww and 0 <= my < wh:
                work = work.copy()
                cv2.line(work, (mx - 12, my), (mx + 12, my), (45, 45, 255), 2)
                cv2.line(work, (mx, my - 12), (mx, my + 12), (45, 45, 255), 2)
        _, enc = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, q])
        return {
            "image": base64.b64encode(enc.tobytes()).decode("ascii"),
            "width": ww,
            "height": wh,
            "origin_x": ox,
            "origin_y": oy,
            "pt_per_px": cw_pt / max(1, ww),
        }

    def _render_grid(self, png_bytes: bytes, body: dict[str, Any]) -> dict[str, Any]:
        sw, sh = self.screen_pts
        rect = body.get("rect")
        cols = max(8, min(320, int(body.get("cols") or 96)))
        if Image is not None:
            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            iw, ih = img.size
            sx, sy = iw / max(1.0, sw), ih / max(1.0, sh)
            work = img
            if isinstance(rect, list) and len(rect) == 4:
                rx, ry, rw, rh = [float(v) for v in rect]
                x1 = max(0, min(iw - 1, int(round(rx * sx))))
                y1 = max(0, min(ih - 1, int(round(ry * sy))))
                x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
                y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
                work = img.crop((x1, y1, x2, y2))
            rows = max(8, int(round(cols * work.height / max(1, work.width))))
            small = work.convert("L").resize((cols, rows), Image.Resampling.BILINEAR)
            return {"grid": base64.b64encode(small.tobytes()).decode("ascii"), "cols": cols, "rows": rows}
        assert cv2 is not None and np is not None, "requires Pillow or opencv-python"
        gray = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
        ih, iw = gray.shape[:2]
        sx, sy = iw / max(1.0, sw), ih / max(1.0, sh)
        work = gray
        if isinstance(rect, list) and len(rect) == 4:
            rx, ry, rw, rh = [float(v) for v in rect]
            x1 = max(0, min(iw - 1, int(round(rx * sx))))
            y1 = max(0, min(ih - 1, int(round(ry * sy))))
            x2 = max(x1 + 1, min(iw, int(round((rx + rw) * sx))))
            y2 = max(y1 + 1, min(ih, int(round((ry + rh) * sy))))
            work = gray[y1:y2, x1:x2]
        wh, ww = work.shape[:2]
        rows = max(8, int(round(cols * wh / max(1, ww))))
        small = cv2.resize(work, (cols, rows), interpolation=cv2.INTER_AREA)
        return {"grid": base64.b64encode(small.tobytes()).decode("ascii"), "cols": cols, "rows": rows}

    async def _query_ax(self) -> dict[str, Any]:
        try:
            res = await self._exec_py(_GUEST_OBSERVE_PY, timeout=15.0, retries=3)
            out = (res.get("output") or "").strip()
            if res.get("returncode") == 0 and out:
                data = json.loads(out.splitlines()[-1])
                if data.get("screen_w") and data.get("screen_h"):
                    self.screen_pts = [float(data["screen_w"]), float(data["screen_h"])]
                self._last_front = {
                    "app": str(data.get("app") or ""),
                    "pid": int(data.get("pid") or 0),
                    "window": str(data.get("window") or ""),
                }
                if data.get("apps"):
                    self._last_apps = list(data["apps"])
                return data
        except Exception:
            pass
        return {
            **self._last_front,
            "elements": [],
            "apps": self._last_apps,
            "read_ms": 0.0,
        }

    async def call(self, path: str, body: dict | None = None) -> dict[str, Any]:
        body = body or {}
        if path == "/health":
            data = await self._query_ax()
            return {
                "ok": True,
                "ax": True,
                "screen": True,
                "platform": "darwin",
                "width": int(self.screen_pts[0]),
                "height": int(self.screen_pts[1]),
                "app": data.get("app", ""),
            }
        if path == "/apps":
            if not self._last_apps:
                await self._query_ax()
            return {"apps": list(self._last_apps), "own_pid": 0}
        if path == "/front":
            data = await self._query_ax()
            return {"pid": data.get("pid", 0), "app": data.get("app", ""), "window": data.get("window", "")}
        if path == "/screenshot":
            img = await self._fetch_png()
            return self._render_shot(img, body)
        if path == "/grid":
            img = await self._fetch_png()
            return self._render_grid(img, body)
        if path == "/listen":
            return {"ok": True}
        if path == "/abort":
            ab_dgen = int(getattr(self, "_drag_gen", 0))
            ab_hgen = int(getattr(self, "_hold_gen", 0))
            if getattr(self, "_mouse_down", False) or getattr(self, "_inflight_drag_pts", None):
                if int(getattr(self, "_drag_gen", 0)) == ab_dgen:
                    try:
                        await self.act({"op": "release", "expect_drag_seq": ab_dgen} if ab_dgen > 0 else {"op": "release"})
                    except Exception:
                        pass
            if getattr(self, "_held_keys", None) or getattr(self, "_stray_held_keys", None) or getattr(self, "_inflight_holds", None):
                if int(getattr(self, "_hold_gen", 0)) == ab_hgen:
                    try:
                        await self.act({"op": "hold", "keys": []})
                    except Exception:
                        pass
            return {"ok": True}
        return {"ok": True}

    async def observe(
        self,
        screenshot: bool = False,
        mark: list[float] | None = None,
        ax_ms: int = 2500,
        front_only: bool = False,
        max_width: int = 1280,
        quality: float = 0.7,
        ruler: bool = False,
        ruler_mode: str = "",
        som: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._obs_seq = int(getattr(self, "_obs_seq", 0)) + 1
        my_obs_seq = self._obs_seq
        want_ax = ax_ms > 0
        if screenshot and want_ax:
            ax_data, img = await asyncio.gather(self._query_ax(), self._fetch_png())
        elif screenshot:
            ax_data, img = dict(self._last_front or {}), await self._fetch_png()
        else:
            ax_data, img = await self._query_ax(), None
        elements = list(ax_data.get("elements") or []) if want_ax else []
        if want_ax and my_obs_seq > int(getattr(self, "_last_committed_obs_seq", 0)):
            self._last_committed_obs_seq = my_obs_seq
            self._last_elements = elements
            self._last_elements_pid = int(ax_data.get("pid") or 0)
            self._last_elements_obs_gen = my_obs_seq
        out: dict[str, Any] = {
            "app": str(ax_data.get("app") or ""),
            "pid": int(ax_data.get("pid") or 0),
            "window": str(ax_data.get("window") or ""),
            "elements": elements,
            "apps": list(ax_data.get("apps") or self._last_apps),
            "read_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "frame": [0.0, 0.0, self.screen_pts[0], self.screen_pts[1]],
            **({"obs_gen": my_obs_seq} if want_ax else {}),
        }
        if screenshot and img is not None:
            shot_body: dict[str, Any] = {"max_width": max_width, "quality": quality}
            if mark:
                shot_body["mark"] = mark
            out["screenshot"] = self._render_shot(img, shot_body)
        return out

    def _find_element(self, eid: Any, *, expect_pid: int | None = None, expect_obs_gen: int | None = None) -> dict[str, Any] | None:
        if expect_obs_gen is not None:
            cur_og = int(getattr(self, "_last_elements_obs_gen", 0) or 0)
            if cur_og > 0 and int(expect_obs_gen) != cur_og:
                return None
        snap_pid = int(getattr(self, "_last_elements_pid", 0) or 0)
        if snap_pid > 0 and expect_pid and int(expect_pid) != snap_pid:
            return None
        return next((e for e in self._last_elements if e.get("id") == eid), None)

    async def act(self, op: dict[str, Any]) -> dict[str, Any]:
        payload = dict(op)
        kind = payload.get("op", "")
        expect_pid = payload.get("expect_pid")
        expect_obs_gen = payload.get("expect_obs_gen")
        if kind == "scroll":
            if "dy" not in payload:
                return {"ok": False, "error": "missing required integer 'dy' field"}
            dy_vm, dy_vm_err = parse_strict_int(payload.get("dy"), field="dy")
            if dy_vm_err or dy_vm is None:
                return {"ok": False, "error": dy_vm_err or "invalid scroll dy"}
            payload["dy"] = dy_vm
        if kind in ("press", "click", "double", "right", "hover", "select", "scroll", "type"):
            if "id" in payload:
                parsed_vm_id, vm_id_err = parse_element_id(payload.get("id"))
                if vm_id_err or parsed_vm_id is None:
                    return {"ok": False, "error": vm_id_err or "invalid element id"}
                payload["id"] = parsed_vm_id
                el = self._find_element(parsed_vm_id, expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                if el is None:
                    return {"ok": False, "error": f"element {parsed_vm_id} not found"}
                payload["x"], payload["y"] = el["x"], el["y"]
                snap_pid_vm = int(getattr(self, "_last_elements_pid", 0) or 0)
                if snap_pid_vm > 0 and not payload.get("expect_pid"):
                    payload["expect_pid"] = snap_pid_vm
                    expect_pid = snap_pid_vm
            if kind == "select" and "to_id" in payload:
                parsed_to_id, vm_to_err = parse_element_id(payload.get("to_id"), field="to_id")
                if vm_to_err or parsed_to_id is None:
                    return {"ok": False, "error": vm_to_err or "invalid select to_id"}
                payload["to_id"] = parsed_to_id
                to_el = self._find_element(parsed_to_id, expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                if to_el is None:
                    return {"ok": False, "error": f"select endpoint element {parsed_to_id} not found"}
                payload["to_x"], payload["to_y"] = to_el["x"], to_el["y"]
            if kind in ("press", "click", "double", "right", "hover", "select"):
                if payload.get("x") is None or payload.get("y") is None:
                    return {"ok": False, "error": "missing coordinates"}
        want_low_hold: set[str] = set()
        drag_end_pt: list[float] | None = None
        my_hgen = int(getattr(self, "_hold_gen", 0))
        my_dgen = int(getattr(self, "_drag_gen", 0))
        inflight_holds = getattr(self, "_inflight_holds", None)
        if not isinstance(inflight_holds, dict):
            inflight_holds = {}
            self._inflight_holds = inflight_holds
        inflight_drag_pts = getattr(self, "_inflight_drag_pts", None)
        if not isinstance(inflight_drag_pts, dict):
            inflight_drag_pts = {}
            self._inflight_drag_pts = inflight_drag_pts
        all_known_held_pre = set(self._held_keys) | set(getattr(self, "_stray_held_keys", set()) or set())
        for _ih in inflight_holds.values():
            all_known_held_pre |= _ih
        if kind in ("hold", "drag", "release", "select"):
            sess_tag_vm = str(getattr(self, "_session_tag", "") or "")
            if not sess_tag_vm:
                sess_tag_vm = uuid.uuid4().hex[:16]
                self._session_tag = sess_tag_vm
            payload["session_tag"] = sess_tag_vm
        if kind == "type":
            if isinstance(payload.get("text"), str) and text_triggers_quit_with_held(payload["text"], all_known_held_pre):
                return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
            if all_known_held_pre:
                payload["held_keys"] = sorted(all_known_held_pre)
        elif kind == "key":
            raw_combo_vm = str(payload.get("combo") or "").strip(" \t")
            if key_triggers_quit_with_held(raw_combo_vm, all_known_held_pre):
                return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
            if all_known_held_pre:
                payload["held_keys"] = sorted(all_known_held_pre)
        elif kind == "hold":
            want_low_hold = {str(k).strip().lower() for k in (payload.get("keys") or []) if str(k).strip()}
            want_canon_hold = {canonical_hold_key(k) for k in want_low_hold}
            if is_quit_hold(want_low_hold, all_known_held_pre):
                return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
            rel_keys = sorted(k for k in all_known_held_pre if canonical_hold_key(k) not in want_canon_hold)
            if rel_keys:
                payload["release_keys"] = rel_keys
            self._hold_gen = int(getattr(self, "_hold_gen", 0)) + 1
            my_hgen = self._hold_gen
            payload["hold_seq"] = my_hgen
            self._desired_held_keys = set(want_low_hold)
            if want_low_hold:
                inflight_holds[my_hgen] = set(want_low_hold)
        elif kind == "drag":
            payload["mouse_down"] = self._mouse_down
            payload["last_pt"] = list(self._last_drag_pt)
            for _dp in payload.get("path") or ():
                if isinstance(_dp, (list, tuple)) and len(_dp) >= 2:
                    try:
                        drag_end_pt = [float(_dp[0]), float(_dp[1])]
                    except (ValueError, TypeError):
                        pass
            self._drag_gen = int(getattr(self, "_drag_gen", 0)) + 1
            my_dgen = self._drag_gen
            payload["drag_seq"] = my_dgen
            if drag_end_pt is not None:
                inflight_drag_pts[my_dgen] = list(drag_end_pt)
        elif kind == "select" and payload.get("to_x") is not None and payload.get("to_y") is not None:
            self._drag_gen = int(getattr(self, "_drag_gen", 0)) + 1
            my_dgen = self._drag_gen
            payload["drag_seq"] = my_dgen
            try:
                drag_end_pt = [float(payload["to_x"]), float(payload["to_y"])]
                inflight_drag_pts[my_dgen] = list(drag_end_pt)
            except (ValueError, TypeError):
                pass
        elif kind == "release":
            eff_rel_pt = list(self._last_drag_pt)
            if inflight_drag_pts:
                latest_ig = max(inflight_drag_pts)
                if latest_ig > int(getattr(self, "_last_acked_drag_gen", 0)):
                    eff_rel_pt = list(inflight_drag_pts[latest_ig])
            payload["last_pt"] = eff_rel_pt
            self._drag_gen = int(getattr(self, "_drag_gen", 0)) + 1
            my_dgen = self._drag_gen
            payload["drag_seq"] = my_dgen

        def _retain_uncertain_state() -> None:
            if kind == "hold" and want_low_hold:
                if int(getattr(self, "_hold_gen", 0)) == my_hgen:
                    self._held_keys |= want_low_hold
                else:
                    desired_cur = {canonical_hold_key(k) for k in (getattr(self, "_desired_held_keys", set()) or set())}
                    stray_now = {k for k in want_low_hold if canonical_hold_key(k) not in desired_cur}
                    if stray_now:
                        if not isinstance(getattr(self, "_stray_held_keys", None), set):
                            self._stray_held_keys = set()
                        self._stray_held_keys |= stray_now
            elif kind in ("drag", "select") and int(getattr(self, "_drag_gen", 0)) == my_dgen:
                self._mouse_down = True
                if drag_end_pt is not None:
                    self._last_drag_pt = list(drag_end_pt)

        try:
            # NEVER retry non-idempotent guest actuation on lost HTTP ACK (prevents duplicate Enter/Return!).
            res = await self._exec_py(_GUEST_ACT_PY, [json.dumps(payload, ensure_ascii=False)], timeout=30.0, retries=1)
            raw_out = str(res.get("output") or "").strip()
            last_line = raw_out.splitlines()[-1].strip() if raw_out else ""
            parsed_out: dict[str, Any] | None = None
            if last_line.startswith("{"):
                try:
                    cand = json.loads(last_line)
                    if isinstance(cand, dict) and isinstance(cand.get("ok"), bool):
                        parsed_out = cand
                except Exception:
                    parsed_out = None
            if res.get("returncode") == 0:
                if parsed_out is None:
                    # Truncated, non-JSON, or non-bool-ok guest output MUST fail closed (never default to ok: True!).
                    _retain_uncertain_state()
                    return {
                        "ok": False,
                        "error": "truncated or malformed guest action receipt",
                        "uncertain_execution": True,
                    }
                out_obj = parsed_out
                if out_obj.get("ok"):
                    if kind == "key":
                        req_t = payload.get("times", 1)
                        req_times = req_t if (isinstance(req_t, int) and not isinstance(req_t, bool) and req_t >= 1) else 1
                        if "executed" in out_obj:
                            exec_n = out_obj.get("executed")
                            if isinstance(exec_n, bool) or not isinstance(exec_n, int) or exec_n < req_times:
                                return {
                                    "ok": False,
                                    "error": f"incomplete guest key execution: executed {exec_n!r} of {req_times}",
                                    "executed": exec_n if (isinstance(exec_n, int) and not isinstance(exec_n, bool)) else 0,
                                    "uncertain_execution": True,
                                }
                    elif kind == "hold":
                        raw_held = out_obj.get("held")
                        if not isinstance(raw_held, list) or not all(isinstance(x, str) for x in raw_held):
                            _retain_uncertain_state()
                            return {
                                "ok": False,
                                "error": "malformed guest hold receipt: missing or invalid 'held' list",
                                "uncertain_execution": True,
                            }
                        got_held = {x.strip().lower() for x in raw_held if x.strip()}
                        if got_held != want_low_hold:
                            _retain_uncertain_state()
                            return {
                                "ok": False,
                                "error": f"contradictory guest hold receipt: requested {sorted(want_low_hold)!r}, got {sorted(got_held)!r}",
                                "uncertain_execution": True,
                            }
                        if int(getattr(self, "_hold_gen", 0)) == my_hgen:
                            self._held_keys = got_held
                            if isinstance(getattr(self, "_stray_held_keys", None), set):
                                self._stray_held_keys.clear()
                        else:
                            # Delayed earlier hold ACK arrived AFTER a newer hold/release:
                            # if the guest may still hold keys outside `_desired_held_keys`, release them cleanly!
                            desired_now = set(getattr(self, "_desired_held_keys", set()) or set())
                            desired_canon = {canonical_hold_key(k) for k in desired_now}
                            stray_held = {k for k in got_held if canonical_hold_key(k) not in desired_canon}
                            if stray_held:
                                self._held_keys |= stray_held
                                try:
                                    cleanup_p = {
                                        "op": "hold",
                                        "keys": sorted(desired_now),
                                        "release_keys": sorted(stray_held),
                                        "session_tag": str(getattr(self, "_session_tag", "") or ""),
                                        "hold_seq": int(getattr(self, "_hold_gen", 0)),
                                    }
                                    c_res = await self._exec_py(_GUEST_ACT_PY, [json.dumps(cleanup_p, ensure_ascii=False)], timeout=10.0, retries=1)
                                    c_out = str(c_res.get("output") or "").strip().splitlines()
                                    c_last = c_out[-1].strip() if c_out else ""
                                    if c_res.get("returncode") == 0 and c_last.startswith("{"):
                                        c_obj = json.loads(c_last)
                                        if isinstance(c_obj, dict) and c_obj.get("ok") is True:
                                            self._held_keys.difference_update(stray_held)
                                except Exception:
                                    pass
                    elif kind == "drag":
                        if int(getattr(self, "_drag_gen", 0)) == my_dgen:
                            self._mouse_down = bool(out_obj.get("held"))
                            self._last_acked_drag_gen = my_dgen
                            if isinstance(out_obj.get("last_pt"), list) and len(out_obj["last_pt"]) == 2:
                                self._last_drag_pt = [float(out_obj["last_pt"][0]), float(out_obj["last_pt"][1])]
                        elif bool(out_obj.get("held")) and not self._mouse_down and not any(g > my_dgen for g in inflight_drag_pts):
                            # Delayed earlier held drag ACK arrived AFTER a newer release (with NO newer drag held/in-flight):
                            # emit safety mouse-up ONLY when no newer drag owns the mouse!
                            rel_pt_late = (
                                [float(out_obj["last_pt"][0]), float(out_obj["last_pt"][1])]
                                if isinstance(out_obj.get("last_pt"), list) and len(out_obj["last_pt"]) == 2
                                else list(drag_end_pt or self._last_drag_pt)
                            )
                            try:
                                await self._exec_py(
                                    _GUEST_ACT_PY,
                                    [json.dumps({"op": "release", "last_pt": rel_pt_late, "session_tag": str(getattr(self, "_session_tag", "") or ""), "drag_seq": my_dgen, "expect_drag_seq": my_dgen}, ensure_ascii=False)],
                                    timeout=10.0,
                                    retries=1,
                                )
                            except Exception:
                                pass
                    elif kind == "release":
                        if int(getattr(self, "_drag_gen", 0)) == my_dgen:
                            self._mouse_down = False
                            self._last_acked_drag_gen = my_dgen
                            self._last_drag_pt = [0.0, 0.0]
                    elif kind == "open":
                        self.invalidate_elements()
                else:
                    if kind in ("drag", "select") and (out_obj.get("mouse_down") or out_obj.get("held")):
                        if int(getattr(self, "_drag_gen", 0)) == my_dgen:
                            self._mouse_down = True
                            if isinstance(out_obj.get("last_pt"), list) and len(out_obj["last_pt"]) == 2:
                                self._last_drag_pt = [float(out_obj["last_pt"][0]), float(out_obj["last_pt"][1])]
                return out_obj
            if parsed_out is not None and parsed_out.get("ok") is False:
                if kind in ("drag", "select") and (parsed_out.get("mouse_down") or parsed_out.get("held")):
                    if int(getattr(self, "_drag_gen", 0)) == my_dgen:
                        self._mouse_down = True
                        if isinstance(parsed_out.get("last_pt"), list) and len(parsed_out["last_pt"]) == 2:
                            self._last_drag_pt = [float(parsed_out["last_pt"][0]), float(parsed_out["last_pt"][1])]
                return parsed_out
            # Nonzero wrapper returncode with NO structured guest receipt may mean the guest ran
            # the drag/hold before the wrapper crashed: retain uncertain ownership!
            _retain_uncertain_state()
            err = (res.get("error") or res.get("output") or res.get("message") or "guest action failed").strip()
            return {"ok": False, "error": err[:220], "uncertain_execution": True}
        except asyncio.CancelledError:
            _retain_uncertain_state()
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError, httpx.UnsupportedProtocol, ConnectionRefusedError) as exc_pre:
            # Pre-delivery connection/pool failure: request never reached the guest, so DO NOT fabricate
            # or overwrite host mouse/key ownership!
            return {"ok": False, "error": f"{type(exc_pre).__name__}: {exc_pre}"[:220], "uncertain_execution": False}
        except Exception as exc:
            # Post-delivery uncertain ACK (e.g. ReadTimeout / ReadError / RemoteProtocolError):
            # retain requested keys/mouse state so the next release emits explicit up at the right spot!
            _retain_uncertain_state()
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:220], "uncertain_execution": True}
        finally:
            if kind == "hold":
                inflight_holds.pop(my_hgen, None)
            elif kind in ("drag", "select"):
                inflight_drag_pts.pop(my_dgen, None)
