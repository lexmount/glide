"""Cross-platform Linux X11 Hands backend implementing Glide's Hands API.

Provides the exact same async interface as macOS `Hands` (`/health`, `/observe`,
`/act`, `/screenshot`, `/grid`, `/patch`, `/front`, `/apps`, `status`, `note`,
`setup`) directly on Linux X11 / Xvfb desktops (OSWorld-Verified, Skydive Game
Bench, Skydive-Arena) with zero subprocess overhead on hot paths:
- Screen capture: `mss` (<10 ms) feeding both `FrameRingBuffer` and an optional
  60 FPS `SharedFrameWriter` mmap ring for sandboxed local vision controllers.
- Input injection: persistent `python-xlib` XTEST connection (<1 ms per event)
  with smooth drags, continuous key holds, and automatic cleanup on exit.
- Accessibility: optional Linux AT-SPI2 control enumeration (skipping
  `gnome-shell` top-bar noise) mapped to Glide's standard `elements` schema.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np

from .ring import FrameRingBuffer, SharedFrameWriter, save_background
from .text_utils import DISALLOWED_HOLD_KEYS, has_disallowed_key_whitespace, is_quit_combo, is_quit_hold, key_triggers_quit_with_held, parse_element_id, parse_strict_int, text_triggers_quit_with_held

# Map Glide / macOS / canonical key names onto X11 keysyms.
_X11_KEYS = {
    " ": "space",
    "space": "space",
    "spacebar": "space",
    "enter": "Return",
    "return": "Return",
    "kp_enter": "KP_Enter",
    "numpad_enter": "KP_Enter",
    "keypad_enter": "KP_Enter",
    "backspace": "BackSpace",
    "bs": "BackSpace",
    "esc": "Escape",
    "escape": "Escape",
    "del": "Delete",
    "delete": "Delete",
    "tab": "Tab",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "arrowleft": "Left",
    "arrowright": "Right",
    "arrowup": "Up",
    "arrowdown": "Down",
    "home": "Home",
    "end": "End",
    "insert": "Insert",
    "pageup": "Prior",
    "page_up": "Prior",
    "pgup": "Prior",
    "pagedown": "Next",
    "page_down": "Next",
    "pgdn": "Next",
    "ctrl": "Control_L",
    "control": "Control_L",
    "primary": "Control_L",
    "cmd": "Control_L",  # Translate macOS Cmd shortcuts cleanly on Linux desktops
    "command": "Control_L",
    "super": "Super_L",
    "meta": "Super_L",
    "win": "Super_L",
    "shift": "Shift_L",
    "alt": "Alt_L",
    "opt": "Alt_L",
    "option": "Alt_L",
    "-": "minus",
    "=": "equal",
    "[": "bracketleft",
    "]": "bracketright",
    ";": "semicolon",
    "'": "apostrophe",
    ",": "comma",
    ".": "period",
    "/": "slash",
    "\\": "backslash",
    "`": "grave",
    "+": "plus",
}
for _i in range(1, 13):
    _X11_KEYS[f"f{_i}"] = f"F{_i}"

_COMMON_APPS = {
    "chrome": "google-chrome",
    "google chrome": "google-chrome",
    "chromium": "chromium",
    "firefox": "firefox",
    "browser": "google-chrome",
    "terminal": "gnome-terminal",
    "files": "nautilus",
    "finder": "nautilus",
    "calculator": "gnome-calculator",
    "libreoffice": "libreoffice",
    "writer": "libreoffice --writer",
    "calc": "libreoffice --calc",
    "impress": "libreoffice --impress",
    "gimp": "gimp",
    "vscode": "code",
    "vs code": "code",
    "visual studio code": "code",
    "vlc": "vlc",
    "thunderbird": "thunderbird",
    "settings": "gnome-control-center",
    "text editor": "gedit",
}


class X11Input:
    """Fast persistent XTEST mouse and keyboard injector."""

    def __init__(self, display: str | None = None) -> None:
        from Xlib import XK, X
        from Xlib import display as xdisplay
        from Xlib.ext import xtest

        self.X, self.XK, self.fake = X, XK, xtest.fake_input
        self.d = xdisplay.Display(display)
        screen = self.d.screen()
        self.w = int(screen.width_in_pixels)
        self.h = int(screen.height_in_pixels)
        self.shift = self.d.keysym_to_keycode(XK.string_to_keysym("Shift_L"))
        self._lock = threading.Lock()
        self.held_keys: set[str] = set()
        self._held_codes: dict[str, int] = {}
        self.mouse_down = False
        self._abort_seq = 0
        self._hold_seq = 0
        self._drag_seq = 0
        self.cursor = [self.w / 2.0, self.h / 2.0]

    _supports_before_press = True
    _DISALLOWED_HOLD_X11_NAMES = frozenset({
        "Return", "KP_Enter", "Escape", "Tab", "ISO_Left_Tab", "KP_Tab",
        "BackSpace", "Delete", "KP_Delete",
    })

    def _is_disallowed_hold_key(self, key: str) -> bool:
        low = str(key).strip(" \t").lower()
        if low in DISALLOWED_HOLD_KEYS:
            return True
        name = _X11_KEYS.get(low, str(key).strip(" \t"))
        if name.lower() in DISALLOWED_HOLD_KEYS or name in self._DISALLOWED_HOLD_X11_NAMES:
            return True
        dis_syms = set()
        for dis_name in self._DISALLOWED_HOLD_X11_NAMES:
            dsym = self.XK.string_to_keysym(dis_name)
            if dsym:
                dis_syms.add(dsym)
        sym = self.XK.string_to_keysym(name) or (ord(key) if len(key) == 1 and ord(key) < 256 else 0)
        if sym and sym in dis_syms:
            return True
        # Check ALL 4 X11 shift/group levels (0..3) of the physical keycode so two-level, Shift,
        # and alternate-modifier (Level3/AltGr) layouts cannot emit a destructive key!
        d_obj = getattr(self, "d", None)
        if sym and d_obj is not None and hasattr(d_obj, "keysym_to_keycode") and hasattr(d_obj, "keycode_to_keysym"):
            try:
                code = d_obj.keysym_to_keycode(sym)
                if code:
                    for lvl in range(4):
                        lvl_sym = d_obj.keycode_to_keysym(code, lvl)
                        if lvl_sym and lvl_sym in dis_syms:
                            return True
            except Exception:
                pass
        return False

    def _keycode_all_syms(self, key: str) -> set[int]:
        """Return all keysyms mapped across X11 levels 0..3 for the physical keycode of `key`."""
        syms: set[int] = set()
        d_obj = getattr(self, "d", None)
        if d_obj is None or not hasattr(d_obj, "keysym_to_keycode") or not hasattr(d_obj, "keycode_to_keysym"):
            return syms
        try:
            k_str = str(key).strip(" \t")
            name = _X11_KEYS.get(k_str, k_str) if (len(k_str) == 1 and k_str != " ") else _X11_KEYS.get(k_str.lower(), k_str)
            sym = self.XK.string_to_keysym(name) or (ord(k_str) if len(k_str) == 1 and ord(k_str) < 256 else 0)
            if sym:
                syms.add(sym)
                code = d_obj.keysym_to_keycode(sym)
                if code:
                    for lvl in range(4):
                        ls = d_obj.keycode_to_keysym(code, lvl)
                        if ls:
                            syms.add(ls)
        except Exception:
            pass
        return syms

    def _held_physical_syms(self, held_keys: Any) -> set[int]:
        out: set[int] = set()
        for hk in (held_keys or ()):
            if str(hk).strip(" \t"):
                out |= self._keycode_all_syms(str(hk))
        return out

    def _is_quit_keycode_with_held(self, key: str, held_keys: Any) -> bool:
        """True when holding/pressing `key` resolves to ANY physical X11 keycode carrying 'q'/'Q' while ANY physical Control/Super/Meta modifier is held."""
        if not held_keys:
            return False
        if is_quit_hold([key], held_keys, linux_quit=True):
            return True
        held_low = {str(k).strip(" \t").lower() for k in held_keys if str(k).strip(" \t")}
        quit_mods = {"cmd", "command", "super", "super_l", "super_r", "meta", "meta_l", "meta_r", "primary", "ctrl", "ctrl_l", "ctrl_r", "control", "control_l", "control_r", "lctrl", "rctrl"}
        quit_mod_x11_syms = {
            s for nm in ("Control_L", "Control_R", "Super_L", "Super_R", "Meta_L", "Meta_R")
            for s in (self.XK.string_to_keysym(nm),) if s
        }
        held_syms = self._held_physical_syms(held_keys)
        has_quit_mod = bool(held_low & quit_mods) or bool(held_syms & quit_mod_x11_syms)
        key_syms = self._keycode_all_syms(key)
        q_syms = {s for s in (self.XK.string_to_keysym("q") or ord("q"), self.XK.string_to_keysym("Q") or ord("Q")) if s}
        if has_quit_mod and bool(key_syms & q_syms):
            return True
        # Also catch reverse order: 'q' already held physically, now pressing a remapped Control/Super key!
        if bool(held_syms & q_syms) and bool(key_syms & quit_mod_x11_syms):
            return True
        return False

    def _is_paste_keycode_with_held(self, key: str, held_keys: Any) -> bool:
        """True when `key` and `held_keys` physically map to Ctrl+V or Shift+Insert across ALL X11 levels 0..3."""
        if not held_keys:
            return False
        held_low = {str(k).strip(" \t").lower() for k in held_keys if str(k).strip(" \t")}
        ctrl_mods = {"ctrl", "ctrl_l", "ctrl_r", "control", "control_l", "control_r", "lctrl", "rctrl", "cmd", "command", "primary"}
        shift_mods = {"shift", "shift_l", "shift_r"}
        ctrl_x11_syms = {s for nm in ("Control_L", "Control_R") for s in (self.XK.string_to_keysym(nm),) if s}
        shift_x11_syms = {s for nm in ("Shift_L", "Shift_R") for s in (self.XK.string_to_keysym(nm),) if s}
        held_syms = self._held_physical_syms(held_keys)
        has_ctrl = bool(held_low & ctrl_mods) or bool(held_syms & ctrl_x11_syms)
        has_shift = bool(held_low & shift_mods) or bool(held_syms & shift_x11_syms)
        key_syms = self._keycode_all_syms(key)
        v_syms = {s for s in (self.XK.string_to_keysym("v") or ord("v"), self.XK.string_to_keysym("V") or ord("V")) if s}
        ins_syms = {s for s in (self.XK.string_to_keysym("Insert"), self.XK.string_to_keysym("KP_Insert")) if s}
        if has_ctrl and bool(key_syms & v_syms):
            return True
        if has_shift and bool(key_syms & ins_syms):
            return True
        if bool(held_syms & v_syms) and bool(key_syms & ctrl_x11_syms):
            return True
        if bool(held_syms & ins_syms) and bool(key_syms & shift_x11_syms):
            return True
        return False

    def _code(self, key: str) -> tuple[int, bool]:
        if len(key) == 1 and key != " ":
            name = _X11_KEYS.get(key, key)
        else:
            name = _X11_KEYS.get(key.lower(), key)
        sym = self.XK.string_to_keysym(name) or (ord(key) if len(key) == 1 and ord(key) < 256 else 0)
        code = self.d.keysym_to_keycode(sym) if sym else 0
        if not code:
            raise ValueError(f"unknown X11 key: {key!r}")
        if self.d.keycode_to_keysym(code, 0) == sym:
            return code, False
        if self.d.keycode_to_keysym(code, 1) == sym:
            return code, True
        raise ValueError(f"X11 key {key!r} requires unsupported shift level (>1)")

    def move(self, x: float, y: float) -> None:
        ix = min(max(0, round(x)), self.w - 1)
        iy = min(max(0, round(y)), self.h - 1)
        with self._lock:
            self.fake(self.d, self.X.MotionNotify, x=ix, y=iy)
            self.d.flush()
            self.cursor = [float(ix), float(iy)]

    def button(
        self,
        down: bool,
        btn: int = 1,
        x: float | None = None,
        y: float | None = None,
        *,
        expected_abort_seq: int | None = None,
    ) -> None:
        with self._lock:
            if expected_abort_seq is not None and int(getattr(self, "_abort_seq", 0)) != int(expected_abort_seq):
                raise RuntimeError("aborted")
            if x is not None and y is not None:
                ix = min(max(0, round(x)), self.w - 1)
                iy = min(max(0, round(y)), self.h - 1)
                self.fake(self.d, self.X.MotionNotify, x=ix, y=iy)
                self.cursor = [float(ix), float(iy)]
            if btn == 1 and down:
                # Commit ownership BEFORE ButtonPress so interruption between press & flush never strands button!
                self.mouse_down = True
            try:
                self.fake(self.d, self.X.ButtonPress if down else self.X.ButtonRelease, btn)
                self.d.flush()
            except Exception:
                if btn == 1 and down:
                    self.mouse_down = False
                raise
            if btn == 1 and not down:
                self.mouse_down = False

    def click(
        self,
        x: float,
        y: float,
        *,
        btn: int = 1,
        clicks: int = 1,
        hold_s: float = 0.025,
        before_press: Callable[[], str | None] | None = None,
    ) -> None:
        self.move(x, y)
        for i in range(clicks):
            if i:
                time.sleep(0.05)
            if before_press is not None:
                err = before_press()
                if err:
                    raise RuntimeError(err)
            self.button(True, btn)
            time.sleep(hold_s)
            self.button(False, btn)

    def scroll(
        self,
        dy: int,
        x: float | None = None,
        y: float | None = None,
        *,
        before_press: Callable[[], str | None] | None = None,
    ) -> None:
        if int(dy) == 0:
            return
        if x is not None and y is not None:
            self.move(x, y)
        # Glide convention: dy < 0 scrolls down (X11 button 5), dy > 0 scrolls up (button 4).
        btn = 5 if dy < 0 else 4
        steps = max(1, min(300, abs(int(dy))))
        pace = 0.008 if steps <= 20 else 0.002
        for _ in range(steps):
            if before_press is not None:
                err = before_press()
                if err:
                    raise RuntimeError(err)
            self.button(True, btn)
            self.button(False, btn)
            time.sleep(pace)

    def drag(
        self,
        path: list[list[float]],
        *,
        step_us: int = 4000,
        hold: bool = False,
        before_press: Callable[[], str | None] | None = None,
        expected_abort_seq: int | None = None,
    ) -> bool:
        if not path:
            return False
        my_ab = int(getattr(self, "_abort_seq", 0)) if expected_abort_seq is None else int(expected_abort_seq)
        pressed_by_call = False
        if not self.mouse_down:
            self.move(path[0][0], path[0][1])
            time.sleep(0.015)
            if int(getattr(self, "_abort_seq", 0)) != my_ab:
                raise RuntimeError("aborted")
            if before_press is not None:
                err = before_press()
                if err:
                    raise RuntimeError(err)
            self.button(True, 1, expected_abort_seq=my_ab)
            pressed_by_call = True
            pts = path[1:]
        else:
            if int(getattr(self, "_abort_seq", 0)) != my_ab:
                raise RuntimeError("aborted")
            if before_press is not None:
                err = before_press()
                if err:
                    raise RuntimeError(err)
            pts = path
        step_s = max(0.001, min(0.02, step_us / 1_000_000.0))
        prev = list(self.cursor)
        try:
            for target in pts:
                dx, dy = target[0] - prev[0], target[1] - prev[1]
                dist = (dx * dx + dy * dy) ** 0.5
                n = max(2, min(40, int(dist / 12) + 1))
                for i in range(1, n + 1):
                    if int(getattr(self, "_abort_seq", 0)) != my_ab:
                        raise RuntimeError("aborted")
                    if before_press is not None:
                        err = before_press()
                        if err:
                            raise RuntimeError(err)
                    t = i / n
                    self.move(prev[0] + dx * t, prev[1] + dy * t)
                    time.sleep(step_s)
                prev = [target[0], target[1]]
        except Exception:
            if pressed_by_call and self.mouse_down:
                try:
                    self.button(False, 1)
                except Exception:
                    pass
            raise
        if int(getattr(self, "_abort_seq", 0)) != my_ab:
            if pressed_by_call and self.mouse_down:
                try:
                    self.button(False, 1)
                except Exception:
                    pass
            raise RuntimeError("aborted")
        if not hold:
            time.sleep(0.02)
            self.button(False, 1)
            return False
        return True

    def release(self) -> None:
        if self.mouse_down:
            self.button(False, 1)

    def key_down(self, key: str, *, expected_abort_seq: int | None = None, hold_seq: int = 0) -> None:
        if self._is_disallowed_hold_key(key):
            raise ValueError(f"refused: {key} is not a key to hold")
        if self._is_quit_keycode_with_held(key, self.held_keys):
            raise ValueError("refused: quit chord is blocked")
        code, _ = self._code(key)
        with self._lock:
            if expected_abort_seq is not None and int(getattr(self, "_abort_seq", 0)) != expected_abort_seq:
                raise RuntimeError("superseded by abort")
            if hold_seq > 0 and hold_seq < int(getattr(self, "_hold_seq", 0)):
                raise RuntimeError("superseded by newer hold or release")
            if hold_seq > 0:
                self._hold_seq = max(int(getattr(self, "_hold_seq", 0)), hold_seq)
            self.held_keys.add(key)
            self._held_codes[key] = code
            try:
                self.fake(self.d, self.X.KeyPress, code)
                self.d.flush()
            except Exception:
                self.held_keys.discard(key)
                self._held_codes.pop(key, None)
                raise

    def key_up(self, key: str) -> None:
        cached = self._held_codes.get(key)
        code = cached if cached is not None else self._code(key)[0]
        with self._lock:
            self.fake(self.d, self.X.KeyRelease, code)
            self.d.flush()
            self.held_keys.discard(key)
            self._held_codes.pop(key, None)

    def set_hold(self, keys: list[str], *, expected_abort_seq: int | None = None, hold_seq: int = 0) -> None:
        want = set(keys)
        # Validate every newly requested key (including disallowed keysyms) BEFORE mutating held state!
        resolved_codes: dict[str, int] = {}
        for k in want:
            if self._is_disallowed_hold_key(k):
                raise ValueError(f"refused: {k} is not a key to hold")
            resolved_codes[k] = self._code(k)[0]
        with self._lock:
            if want:
                if expected_abort_seq is not None and int(getattr(self, "_abort_seq", 0)) != expected_abort_seq:
                    raise RuntimeError("superseded by abort")
                if hold_seq > 0 and hold_seq < int(getattr(self, "_hold_seq", 0)):
                    raise RuntimeError("superseded by newer hold or release")
            if hold_seq > 0:
                self._hold_seq = max(int(getattr(self, "_hold_seq", 0)), hold_seq)
            if want and self._is_quit_keycode_with_held(next(iter(want)), want | self.held_keys):
                raise ValueError("refused: quit chord is blocked")
            for k in list(self.held_keys - want):
                cached = self._held_codes.get(k)
                code = cached if cached is not None else self._code(k)[0]
                self.fake(self.d, self.X.KeyRelease, code)
                self.held_keys.discard(k)
                self._held_codes.pop(k, None)
            for k in want:
                if k not in self.held_keys:
                    code = resolved_codes[k]
                    self.held_keys.add(k)
                    self._held_codes[k] = code
                    self.fake(self.d, self.X.KeyPress, code)
            self.d.flush()

    def key_combo(self, combo: str, times: int = 1) -> None:
        raw_s = str(combo)
        if has_disallowed_key_whitespace(raw_s):
            raise ValueError(f"invalid key combo: {combo!r}")
        raw_parts = [p.strip(" \t") for p in raw_s.split("+")]
        if not raw_parts or any(not p for p in raw_parts):
            raise ValueError(f"invalid key combo: {combo!r}")
        mod_names = {
            "ctrl", "ctrl_l", "ctrl_r", "control", "control_l", "control_r",
            "alt", "alt_l", "alt_r", "option", "opt", "iso_level3_shift",
            "shift", "shift_l", "shift_r",
            "super", "super_l", "super_r", "meta", "meta_l", "meta_r",
            "cmd", "command", "win", "primary",
        }
        mods: list[str] = []
        mains: list[str] = []
        for p in raw_parts:
            if p.lower() in mod_names:
                mods.append(p)
            else:
                mains.append(p)
        if len(mains) != 1:
            raise ValueError(f"invalid key combo (expected 1 main key): {combo!r}")
        ordered = mods + mains
        codes = [self._code(p) for p in ordered]
        for idx_m, (_, mod_shift) in enumerate(codes[:-1]):
            if mod_shift:
                raise ValueError(f"cannot press shifted modifier {ordered[idx_m]!r} in combo {combo!r}")
        if len(codes) == 1 and codes[0][1] and not getattr(self, "shift", 0):
            raise ValueError(f"cannot press shifted key {combo!r}: Shift_L keycode unavailable")
        if len(codes) > 1 and codes[-1][1]:
            has_shift_mod = any(p.lower() in ("shift", "shift_l", "shift_r") for p in mods)
            if not has_shift_mod:
                if not getattr(self, "shift", 0):
                    raise ValueError(f"cannot press shifted combo {combo!r}: Shift_L keycode unavailable")
                raise ValueError(f"cannot press shifted key {mains[0]!r} in unmodified combo {combo!r}")
        for _ in range(max(1, min(100, times))):
            with self._lock:
                for code, shifted in codes[:-1]:
                    self.fake(self.d, self.X.KeyPress, code)
                last_code, last_shift = codes[-1]
                if last_shift and len(codes) == 1:
                    self.fake(self.d, self.X.KeyPress, self.shift)
                self.fake(self.d, self.X.KeyPress, last_code)
                self.fake(self.d, self.X.KeyRelease, last_code)
                if last_shift and len(codes) == 1:
                    self.fake(self.d, self.X.KeyRelease, self.shift)
                for code, _ in reversed(codes[:-1]):
                    self.fake(self.d, self.X.KeyRelease, code)
                self.d.flush()
            if times > 1:
                time.sleep(0.02)

    def preflight_ascii(self, text: str, *, enter: bool = False, replace: bool = False) -> None:
        """Validate every ASCII character (including Return/Tab/BackSpace and Shift_L) maps to valid X11 keycodes before mutating target content."""
        checked_ret = False
        checked_tab = False
        if replace:
            _, ctrl_shift = self._code("ctrl")
            if ctrl_shift:
                raise ValueError("cannot select all with ctrl+a: 'ctrl' requires Shift in active keyboard layout")
            _, a_shift = self._code("a")
            if a_shift:
                raise ValueError("cannot select all with ctrl+a: 'a' requires Shift in active keyboard layout")
            _, bs_shift = self._code("BackSpace")
            if bs_shift and not getattr(self, "shift", 0):
                raise ValueError("cannot press shifted BackSpace: Shift_L keycode unavailable")
        if enter:
            _, ret_shift = self._code("Return")
            if ret_shift and not getattr(self, "shift", 0):
                raise ValueError("cannot press shifted Return: Shift_L keycode unavailable")
            checked_ret = True
        for ch in text:
            if ch == "\n":
                if not checked_ret:
                    _, ret_shift = self._code("Return")
                    if ret_shift and not getattr(self, "shift", 0):
                        raise ValueError("cannot press shifted Return: Shift_L keycode unavailable")
                    checked_ret = True
                continue
            if ch == "\t":
                if not checked_tab:
                    _, tab_shift = self._code("Tab")
                    if tab_shift and not getattr(self, "shift", 0):
                        raise ValueError("cannot press shifted Tab: Shift_L keycode unavailable")
                    checked_tab = True
                continue
            if ord(ch) < 32 or ord(ch) == 127:
                raise ValueError(f"unknown X11 key: {ch!r}")
            _, shifted = self._code(ch)
            if shifted and not getattr(self, "shift", 0):
                raise ValueError(f"cannot type shifted ASCII character {ch!r}: Shift_L keycode unavailable")

    def type_text(self, text: str) -> None:
        # Use fast XTEST for ASCII; fall back to xdotool for non-ASCII Unicode.
        if all(ord(ch) < 128 for ch in text):
            norm = text.replace("\r\n", "\n").replace("\r", "\n")
            self.preflight_ascii(norm)
            for ch in norm:
                if ch == "\n":
                    self.key_combo("Return")
                    continue
                if ch == "\t":
                    self.key_combo("Tab")
                    continue
                code, shifted = self._code(ch)
                with self._lock:
                    if shifted:
                        self.fake(self.d, self.X.KeyPress, self.shift)
                    self.fake(self.d, self.X.KeyPress, code)
                    self.fake(self.d, self.X.KeyRelease, code)
                    if shifted:
                        self.fake(self.d, self.X.KeyRelease, self.shift)
                    self.d.flush()
                time.sleep(0.004)
        elif shutil.which("xdotool"):
            res = subprocess.run(["xdotool", "type", "--delay", "12", "--clearmodifiers", "--", text], check=False, timeout=15)
            if res.returncode != 0:
                raise RuntimeError(f"xdotool type failed with exit code {res.returncode}")
        else:
            raise ValueError("cannot type non-ASCII text on Linux X11 without xdotool")

    def release_all(self) -> None:
        self.set_hold([])
        self.release()

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            try:
                self.d.close()
            except Exception:
                pass


def _encode_jpeg(rgb: np.ndarray, *, max_width: int = 1280, quality: float = 0.7, mark: list[float] | None = None) -> tuple[str, int, int, float]:
    """Resize if needed, optionally draw Glide's red landing crosshair, and return (b64_jpeg, w, h, pt_per_px)."""
    import cv2

    h, w = rgb.shape[:2]
    scale = min(1.0, float(max_width) / float(w)) if max_width > 0 and w > max_width else 1.0
    out_w = max(1, round(w * scale))
    out_h = max(1, round(h * scale))
    img = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb.copy()
    if mark and len(mark) >= 2:
        mx = max(0, min(out_w - 1, round(float(mark[0]) * scale)))
        my = max(0, min(out_h - 1, round(float(mark[1]) * scale)))
        bgr_red = (255, 32, 32)  # RGB array here
        cv2.circle(img, (mx, my), 11, (255, 255, 255), 2)
        cv2.circle(img, (mx, my), 10, bgr_red, 2)
        cv2.line(img, (mx - 15, my), (mx + 15, my), bgr_red, 2)
        cv2.line(img, (mx, my - 15), (mx, my + 15), bgr_red, 2)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), max(20, min(95, int(round(quality * 100))))])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    pt_per_px = float(w) / float(out_w)
    return base64.b64encode(buf.tobytes()).decode("ascii"), out_w, out_h, pt_per_px


def _query_atspi(max_elements: int = 160, timeout_s: float = 1.2, *, front_pid: int = 0) -> list[dict[str, Any]]:
    """Best-effort Linux AT-SPI2 accessibility tree snapshot matching Glide's element schema.

    Skips `gnome-shell` top-bar chrome so foreground app controls appear first.
    Never raises if AT-SPI is unavailable (e.g., minimal Xvfb container).
    """
    try:
        import gi  # type: ignore

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi  # type: ignore
    except Exception:
        return []

    t_end = time.monotonic() + timeout_s
    elements: list[dict[str, Any]] = []
    interesting_roles = {
        "push button", "toggle button", "check box", "radio button", "menu item",
        "text", "entry", "password text", "combo box", "page tab", "link",
        "slider", "spin button", "list item", "tree item", "table cell", "icon",
        "menu", "document web", "heading",
    }
    try:
        desktop = Atspi.get_desktop(0)
        if desktop is None:
            return []
        apps = []
        for i in range(desktop.get_child_count()):
            app = desktop.get_child_at_index(i)
            if not app:
                continue
            aname = (app.get_name() or "").lower()
            if aname in ("gnome-shell", "mutter", "xdg-desktop-portal"):
                continue
            try:
                apid = int(app.get_process_id() or 0)
            except Exception:
                apid = 0
            if front_pid > 0:
                # Fail closed when foreground-only filtering is active: never leak apps whose PID is unknown/0 or mismatched!
                if apid <= 0 or apid != front_pid:
                    continue
            apps.append((app, apid))

        def walk(node: Any, depth: int, root_pid: int) -> None:
            if len(elements) >= max_elements or time.monotonic() > t_end or depth > 14:
                return
            try:
                if hasattr(node, "get_process_id"):
                    try:
                        npid = int(node.get_process_id() or 0)
                    except Exception:
                        npid = 0
                    if front_pid > 0 and npid > 0 and npid != front_pid:
                        return
                    # A PID-zero application root MUST NEVER expose a positive-PID background child!
                    if root_pid <= 0 and npid > 0 and (front_pid <= 0 or npid != front_pid):
                        return
                role = (node.get_role_name() or "").lower()
                states = node.get_state_set()
                visible = states.contains(Atspi.StateType.VISIBLE) and states.contains(Atspi.StateType.SHOWING)
                if not visible and depth > 1:
                    return
                name = (node.get_name() or "").strip()
                if role in interesting_roles or (name and states.contains(Atspi.StateType.FOCUSABLE)):
                    comp = node.get_component_iface()
                    if comp:
                        ext = comp.get_extents(Atspi.CoordType.SCREEN)
                        if ext.width > 1 and ext.height > 1:
                            val = ""
                            try:
                                ti = node.get_text_iface()
                                if ti:
                                    nch = min(160, ti.get_character_count())
                                    val = ti.get_text(0, nch) or ""
                            except Exception:
                                pass
                            st_flags = []
                            if states.contains(Atspi.StateType.FOCUSED):
                                st_flags.append("focused")
                            if states.contains(Atspi.StateType.CHECKED):
                                st_flags.append("checked")
                            if states.contains(Atspi.StateType.SELECTED):
                                st_flags.append("selected")
                            if not states.contains(Atspi.StateType.SENSITIVE):
                                st_flags.append("disabled")
                            elements.append(
                                {
                                    "id": len(elements) + 1,
                                    "role": role.title().replace(" ", ""),
                                    "name": name[:120],
                                    "value": val[:120],
                                    "state": ",".join(st_flags),
                                    "x": float(ext.x + ext.width / 2.0),
                                    "y": float(ext.y + ext.height / 2.0),
                                    "w": float(ext.width),
                                    "h": float(ext.height),
                                    "off": False,
                                    "web": False,
                                }
                            )
                n_child = min(60, node.get_child_count())
                for ci in range(n_child):
                    ch = node.get_child_at_index(ci)
                    if ch:
                        walk(ch, depth + 1, root_pid)
            except Exception:
                return

        for app, apid in apps:
            if len(elements) >= max_elements or time.monotonic() > t_end:
                break
            walk(app, 0, apid)
    except Exception:
        return []
    return elements


def _active_window_info(display_name: str | None = None) -> dict[str, Any]:
    """Read active window title, app class, pid, and geometry via EWMH/xprop."""
    info: dict[str, Any] = {"app": "Desktop", "bundle": "", "window": "", "pid": 0, "frame": [], "apps": []}
    try:
        from Xlib import X
        from Xlib import display as xdisplay

        d = xdisplay.Display(display_name)
        try:
            root = d.screen().root
            sw, sh = int(d.screen().width_in_pixels), int(d.screen().height_in_pixels)
            info["frame"] = [0.0, 0.0, float(sw), float(sh)]
            atom_active = d.intern_atom("_NET_ACTIVE_WINDOW")
            prop = root.get_full_property(atom_active, X.AnyPropertyType)
            if prop and prop.value and prop.value[0]:
                win = d.create_resource_object("window", int(prop.value[0]))
                cls = win.get_wm_class()
                if cls:
                    info["app"] = str(cls[-1])
                    info["bundle"] = str(cls[0])
                name_prop = win.get_full_property(d.intern_atom("_NET_WM_NAME"), 0)
                if name_prop and name_prop.value:
                    val = name_prop.value
                    info["window"] = val.decode("utf-8", "replace") if isinstance(val, bytes) else str(val)
                else:
                    wm_name = win.get_wm_name()
                    if wm_name:
                        info["window"] = str(wm_name)
                pid_prop = win.get_full_property(d.intern_atom("_NET_WM_PID"), X.AnyPropertyType)
                if pid_prop and pid_prop.value:
                    info["pid"] = int(pid_prop.value[0])
                geom = win.get_geometry()
                coords = root.translate_coords(win, 0, 0)
                if geom.width > 80 and geom.height > 60:
                    info["frame"] = [
                        float(max(0, coords.x)),
                        float(max(0, coords.y)),
                        float(min(sw - max(0, coords.x), geom.width)),
                        float(min(sh - max(0, coords.y), geom.height)),
                    ]
        finally:
            d.close()
    except Exception:
        pass
    return info


class LinuxHands:
    """In-process Linux X11 Hands implementation compatible with Glide's `Hands`."""

    def __init__(
        self,
        *,
        display: str | None = None,
        shared_frames_path: str | None = None,
        capture_fps: float = 60.0,
        enable_atspi: bool = True,
        log=print,
    ) -> None:
        self.display = display or os.environ.get("DISPLAY") or ":0"
        self.log = log
        self.enable_atspi = enable_atspi
        self.input = X11Input(self.display)
        self.width = self.input.w
        self.height = self.input.h
        self.ring = FrameRingBuffer(maxlen=240, min_interval_s=0.05)
        self.shared_path = shared_frames_path
        self._writer: SharedFrameWriter | None = None
        self._stop_evt = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._last_elements: list[dict[str, Any]] = []
        self._last_rgb: np.ndarray | None = None
        self._last_rgb_lock = threading.Lock()
        self._capture_fps = capture_fps
        self._start_capture()

    def _start_capture(self) -> None:
        if self.shared_path:
            self._writer = SharedFrameWriter(self.shared_path, self.width, self.height)

        def loop() -> None:
            import cv2
            import mss

            cv2.setNumThreads(1)
            with mss.MSS() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                due = time.monotonic()
                last_ring_t = 0.0
                while not self._stop_evt.is_set():
                    try:
                        shot = sct.grab(mon)
                        bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
                        rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
                        now_m = time.monotonic()
                        now_w = time.time()
                        with self._last_rgb_lock:
                            self._last_rgb = rgb
                        if self._writer is not None:
                            self._writer.write(rgb, now_w)
                        if now_m - last_ring_t >= 0.05:
                            self.ring.push(rgb, mono_t=now_m, wall_t=now_w)
                            last_ring_t = now_m
                    except Exception:
                        time.sleep(0.05)
                    due = max(due + 1.0 / max(1.0, self._capture_fps), time.monotonic())
                    wait = due - time.monotonic()
                    if wait > 0:
                        self._stop_evt.wait(wait)

        self._cap_thread = threading.Thread(target=loop, name="glide-x11-capture", daemon=True)
        self._cap_thread.start()
        # Wait briefly for the first frame so immediate observe() never returns empty.
        for _ in range(100):
            with self._last_rgb_lock:
                if self._last_rgb is not None:
                    break
            time.sleep(0.01)

    def latest_rgb(self) -> np.ndarray:
        with self._last_rgb_lock:
            if self._last_rgb is not None:
                return self._last_rgb.copy()
        import cv2
        import mss

        with mss.MSS() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(mon)
            bgra = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
            rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
        with self._last_rgb_lock:
            self._last_rgb = rgb
        return rgb.copy()

    def publish_background(self) -> None:
        """Estimate and publish a clean background frame for sandboxed controllers."""
        if not self.shared_path:
            return
        frames = [f.rgb for f in self.ring.recent(9)]
        if len(frames) >= 3:
            stack = np.stack(frames, axis=-1)
            med = np.median(stack, axis=-1).astype(np.uint8)
            save_background(self.shared_path, med)

    def close(self) -> None:
        self._stop_evt.set()
        if self._cap_thread and self._cap_thread.is_alive():
            self._cap_thread.join(timeout=1.5)
        if self._writer:
            self._writer.close()
            self._writer = None
        self.input.close()

    # -- Glide Hands API ---------------------------------------------------

    async def setup(self, about: dict) -> None:
        return None

    async def note(self, text: str) -> None:
        return None

    async def status(self, state: str, text: str | None = None, steps: list[str] | None = None) -> None:
        return None

    async def call(self, path: str, body: dict | None = None) -> dict[str, Any]:
        body = body or {}
        if path == "/health":
            return {"ax": True, "screen": True, "platform": "linux", "width": self.width, "height": self.height}
        if path == "/apps":
            return {"apps": sorted(_COMMON_APPS.keys()), "own_pid": os.getpid()}
        if path == "/front":
            info = await asyncio.to_thread(_active_window_info, self.display)
            return {"pid": info["pid"], "app": info["app"], "window": info["window"]}
        if path == "/screenshot":
            return await asyncio.to_thread(self._screenshot_sync, body)
        if path == "/grid":
            return await asyncio.to_thread(self._grid_sync, body)
        if path == "/listen":
            return {"ok": True}
        if path == "/abort":
            def _do_abort_x11() -> None:
                with self.input._lock:
                    self.input._abort_seq = int(getattr(self.input, "_abort_seq", 0)) + 1
                    self.input._hold_seq = int(getattr(self.input, "_hold_seq", 0)) + 1
                    self.input._drag_seq = int(getattr(self.input, "_drag_seq", 0)) + 1
                    if getattr(self.input, "mouse_down", False):
                        try:
                            self.input.fake(self.input.d, self.input.X.ButtonRelease, 1)
                            self.input.d.flush()
                        finally:
                            self.input.mouse_down = False
                    for hk_ab in list(getattr(self.input, "held_keys", ()) or ()):
                        cached_ab = getattr(self.input, "_held_codes", {}).get(hk_ab)
                        try:
                            kc_ab = cached_ab if cached_ab is not None else self.input._code(hk_ab)[0]
                            self.input.fake(self.input.d, self.input.X.KeyRelease, kc_ab)
                        except Exception:
                            pass
                        self.input.held_keys.discard(hk_ab)
                        getattr(self.input, "_held_codes", {}).pop(hk_ab, None)
                    try:
                        self.input.d.flush()
                    except Exception:
                        pass
            await asyncio.to_thread(_do_abort_x11)
            return {"ok": True}
        return {"ok": True}

    def _crop_rgb(self, rect: list[float] | None) -> tuple[np.ndarray, float, float]:
        rgb = self.latest_rgb()
        if not rect or len(rect) != 4:
            return rgb, 0.0, 0.0
        x = max(0, min(self.width - 1, int(round(rect[0]))))
        y = max(0, min(self.height - 1, int(round(rect[1]))))
        w = max(1, min(self.width - x, int(round(rect[2]))))
        h = max(1, min(self.height - y, int(round(rect[3]))))
        return rgb[y : y + h, x : x + w], float(x), float(y)

    def _screenshot_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        rect = body.get("rect")
        rgb, ox, oy = self._crop_rgb(rect)
        mark = body.get("mark")
        local_mark = [mark[0] - ox, mark[1] - oy] if mark and len(mark) >= 2 else None
        max_w = int(body.get("max_width") or 1280)
        quality = float(body.get("quality") or 0.7)
        b64, out_w, out_h, pt_per_px = _encode_jpeg(rgb, max_width=max_w, quality=quality, mark=local_mark)
        return {
            "image": b64,
            "width": out_w,
            "height": out_h,
            "pt_per_px": pt_per_px,
            "origin_x": ox,
            "origin_y": oy,
        }

    def _grid_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        import cv2

        cols = max(4, min(320, int(body.get("cols") or 96)))
        rgb, _, _ = self._crop_rgb(body.get("rect"))
        h, w = rgb.shape[:2]
        rows = max(1, round(cols * h / max(1, w)))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        return {"grid": base64.b64encode(small.tobytes()).decode("ascii"), "cols": cols, "rows": rows}

    def invalidate_elements(self) -> None:
        """Invalidate cached AX elements and fence out any in-flight earlier `observe()` call."""
        self._obs_seq = int(getattr(self, "_obs_seq", 0)) + 1
        self._last_committed_obs_seq = self._obs_seq
        self._last_elements = []
        self._last_elements_pid = 0
        self._last_elements_obs_gen = 0

    async def observe(
        self,
        screenshot: bool = False,
        mark: list[float] | None = None,
        ax_ms: int = 1200,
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
        info = await asyncio.to_thread(_active_window_info, self.display)
        want_ax = bool(self.enable_atspi and ax_ms > 0)
        active_pid_obs = int((info or {}).get("pid") or 0)
        elements = (
            await asyncio.to_thread(_query_atspi, 160, min(1.5, max(0.3, ax_ms / 1000.0)), front_pid=active_pid_obs)
            if want_ax
            else []
        )
        if want_ax and my_obs_seq > int(getattr(self, "_last_committed_obs_seq", 0)):
            self._last_committed_obs_seq = my_obs_seq
            self._last_elements = elements
            self._last_elements_pid = int((info or {}).get("pid") or 0)
            self._last_elements_obs_gen = my_obs_seq
        read_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out: dict[str, Any] = {
            **info,
            "elements": elements,
            "read_ms": read_ms,
            **({"obs_gen": my_obs_seq} if want_ax else {}),
        }
        if screenshot:
            # Always capture full screen on Linux so coordinates never clip across popups/menus.
            out["screenshot"] = await asyncio.to_thread(
                self._screenshot_sync,
                {"max_width": max_width, "quality": quality, **({"mark": mark} if mark else {})},
            )
            out["frame"] = [0.0, 0.0, float(self.width), float(self.height)]
        return out

    def _find_element(self, eid: Any, *, expect_pid: int | None = None, expect_obs_gen: int | None = None) -> dict[str, Any] | None:
        if expect_obs_gen is not None:
            cur_og = int(getattr(self, "_last_elements_obs_gen", 0) or 0)
            if cur_og > 0 and int(expect_obs_gen) != cur_og:
                return None
        snap_pid = int(getattr(self, "_last_elements_pid", 0) or 0)
        if snap_pid > 0:
            if expect_pid and int(expect_pid) != snap_pid:
                return None
            info = _active_window_info(getattr(self, "display", None))
            cur_pid = int((info or {}).get("pid") or 0)
            if cur_pid > 0 and cur_pid != snap_pid:
                return None
        return next((e for e in self._last_elements if e.get("id") == eid), None)

    async def act(self, op: dict[str, Any]) -> dict[str, Any]:
        # Capture monotonic abort & hold/drag sequences BEFORE yielding to worker thread so a delayed
        # Linux acquisition that resumes AFTER halt/cleanup/release can NEVER press a stale key!
        snap_ab = int(getattr(getattr(self, "input", None), "_abort_seq", 0))
        my_hseq = 0
        if op.get("op") == "hold":
            self._hold_gen = int(getattr(self, "_hold_gen", 0)) + 1
            my_hseq = self._hold_gen
        return await asyncio.to_thread(self._act_sync, op, snap_ab, my_hseq)

    def _act_sync(self, op: dict[str, Any], snap_ab: int | None = None, my_hseq: int = 0) -> dict[str, Any]:
        kind = op.get("op")
        try:
            if "id" in op:
                parsed_eid, eid_err = parse_element_id(op.get("id"))
                if eid_err or parsed_eid is None:
                    return {"ok": False, "error": eid_err or "invalid element id"}
                op = {**op, "id": parsed_eid}
            expect_pid = op.get("expect_pid")
            expect_obs_gen = op.get("expect_obs_gen")
            if "id" in op and not expect_pid:
                snap_pid_auto = int(getattr(self, "_last_elements_pid", 0) or 0)
                if snap_pid_auto > 0:
                    expect_pid = snap_pid_auto

            def _check_pid() -> str | None:
                if not expect_pid:
                    return None
                info = _active_window_info(getattr(self, "display", None))
                cur_pid = int((info or {}).get("pid") or 0)
                if cur_pid != int(expect_pid):
                    cur_app = str((info or {}).get("app") or "unknown")
                    return f"refused: {cur_app} is in front (pid={cur_pid}), expected pid={int(expect_pid)}"
                return None

            if kind in ("type", "key", "hold", "set_value", "paste_image"):
                pid_err = _check_pid()
                if pid_err:
                    return {"ok": False, "error": pid_err}
                if (
                    op.get("expect_focus_value") is not None
                    or op.get("expect_focused_type")
                    or op.get("expect_focus_id") is not None
                ):
                    return {"ok": False, "error": "refused: cannot verify focused field/value on Linux X11 before guarded submission"}

            if kind in ("press", "click", "double", "right", "hover"):
                x, y = op.get("x"), op.get("y")
                if "id" in op:
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                    el = self._find_element(op["id"], expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                    if not el:
                        return {"ok": False, "error": f"element {op['id']} not found"}
                    x, y = el["x"], el["y"]
                if x is None or y is None:
                    return {"ok": False, "error": "missing coordinates"}
                fx, fy = float(x), float(y)
                bp_kw = {"before_press": _check_pid} if (expect_pid and getattr(self.input, "_supports_before_press", False)) else {}
                if expect_pid and not bp_kw:
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                if kind == "hover":
                    self.input.move(fx, fy)
                elif kind == "right":
                    self.input.click(fx, fy, btn=3, **bp_kw)
                elif kind == "double":
                    self.input.click(fx, fy, btn=1, clicks=2, **bp_kw)
                else:
                    self.input.click(fx, fy, btn=1, clicks=1, hold_s=0.015 if op.get("quick") else 0.025, **bp_kw)
                return {"ok": True}

            if kind == "type":
                if "text" not in op or not isinstance(op.get("text"), str):
                    return {"ok": False, "error": "missing or non-string required 'text' field"}
                text = op["text"]
                if text_triggers_quit_with_held(text, getattr(self.input, "held_keys", ()), linux_quit=True):
                    return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
                norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
                has_non_ascii = bool(norm_text) and any(ord(ch) >= 128 for ch in norm_text)
                # Fail BEFORE clicking or issuing Ctrl+A/BackSpace if ANY character or Return/Tab
                # cannot be typed on X11 (or if xdotool is missing/failing for non-ASCII!).
                if op.get("enter") and hasattr(self.input, "_code"):
                    try:
                        _, ret_s_pf = self.input._code("Return")
                        if ret_s_pf and not getattr(self.input, "shift", 0):
                            return {"ok": False, "error": "cannot press shifted Return: Shift_L keycode unavailable"}
                    except ValueError as exc_ret_pf:
                        return {"ok": False, "error": str(exc_ret_pf)}
                if has_non_ascii:
                    if not shutil.which("xdotool"):
                        return {"ok": False, "error": "cannot type non-ASCII text on Linux X11 without xdotool"}
                    probe_xd = subprocess.run(
                        ["xdotool", "type", "--delay", "12", "--clearmodifiers", "--", ""],
                        check=False,
                        timeout=5,
                    )
                    if probe_xd.returncode != 0:
                        return {"ok": False, "error": f"xdotool type failed with exit code {probe_xd.returncode}"}
                elif norm_text or op.get("enter") or op.get("replace"):
                    try:
                        if hasattr(self.input, "preflight_ascii"):
                            self.input.preflight_ascii(norm_text, enter=bool(op.get("enter")), replace=bool(op.get("replace")))
                        else:
                            for ch_pf in norm_text:
                                if ch_pf == "\n" and hasattr(self.input, "_code"):
                                    _, rs_pf = self.input._code("Return")
                                    if rs_pf and not getattr(self.input, "shift", 0):
                                        raise ValueError("cannot press shifted Return: Shift_L keycode unavailable")
                                elif ch_pf == "\t" and hasattr(self.input, "_code"):
                                    _, ts_pf = self.input._code("Tab")
                                    if ts_pf and not getattr(self.input, "shift", 0):
                                        raise ValueError("cannot press shifted Tab: Shift_L keycode unavailable")
                                elif ch_pf not in ("\n", "\t") and (ord(ch_pf) < 32 or ord(ch_pf) == 127):
                                    raise ValueError(f"unknown X11 key: {ch_pf!r}")
                    except ValueError as exc_pf:
                        return {"ok": False, "error": str(exc_pf)}
                bp_t_kw = {"before_press": _check_pid} if (expect_pid and getattr(self.input, "_supports_before_press", False)) else {}
                if "id" in op:
                    el = self._find_element(op["id"], expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                    if not el:
                        return {"ok": False, "error": f"element {op['id']} not found"}
                    self.input.click(float(el["x"]), float(el["y"]), **bp_t_kw)
                    time.sleep(0.05)
                elif "x" in op or "y" in op:
                    if op.get("x") is None or op.get("y") is None:
                        return {"ok": False, "error": "missing required coordinate x or y for type"}
                    self.input.click(float(op["x"]), float(op["y"]), **bp_t_kw)
                    time.sleep(0.05)
                if op.get("replace"):
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                    self.input.key_combo("ctrl+a")
                    time.sleep(0.03)
                    if not has_non_ascii:
                        pid_err = _check_pid()
                        if pid_err:
                            return {"ok": False, "error": pid_err}
                        self.input.key_combo("BackSpace")
                        time.sleep(0.03)
                emitted_returns = 0
                if text:
                    norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
                    if has_non_ascii:
                        # Type the full non-ASCII payload atomically via one xdotool invocation so a
                        # failing non-ASCII segment (e.g. `abc\né`) NEVER overwrites existing content
                        # with an ASCII prefix or emits a stray Return before failing!
                        pid_err = _check_pid()
                        if pid_err:
                            return {"ok": False, "error": pid_err}
                        res_xd = subprocess.run(
                            ["xdotool", "type", "--delay", "12", "--clearmodifiers", "--", norm_text],
                            check=False,
                            timeout=15,
                        )
                        if res_xd.returncode != 0:
                            return {"ok": False, "error": f"xdotool type failed with exit code {res_xd.returncode}"}
                        emitted_returns += norm_text.count("\n")
                    elif expect_pid:
                        for ch in norm_text:
                            pid_err = _check_pid()
                            if pid_err:
                                return {"ok": False, "error": pid_err}
                            if ch == "\n":
                                time.sleep(0.01)
                                pid_err = _check_pid()
                                if pid_err:
                                    return {"ok": False, "error": pid_err}
                                self.input.key_combo("Return")
                                emitted_returns += 1
                            else:
                                self.input.type_text(ch)
                    else:
                        self.input.type_text(text)
                        emitted_returns += norm_text.count("\n")
                if op.get("enter"):
                    time.sleep(0.03)
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                    self.input.key_combo("Return")
                    emitted_returns += 1
                return {"ok": True, "emitted_returns": emitted_returns}

            if kind == "key":
                raw_combo = str(op.get("combo") or "")
                if has_disallowed_key_whitespace(raw_combo):
                    return {"ok": False, "error": f"invalid key combo: {raw_combo!r}"}
                combo = raw_combo.strip(" \t")
                if not combo:
                    return {"ok": False, "error": "empty key combo"}
                if is_quit_combo(combo, linux_quit=True) or key_triggers_quit_with_held(combo, getattr(self.input, "held_keys", ()), linux_quit=True):
                    return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
                raw_times = op.get("times", 1)
                if "times" in op and (isinstance(raw_times, bool) or not isinstance(raw_times, int) or raw_times < 1 or raw_times > 100):
                    return {"ok": False, "error": f"invalid key times: {raw_times!r}"}
                n_times = int(raw_times)
                try:
                    if expect_pid and n_times > 1:
                        for i in range(n_times):
                            if i > 0:
                                time.sleep(0.02)
                            pid_err = _check_pid()
                            if pid_err:
                                return {"ok": False, "error": pid_err, **({"executed": i} if i > 0 else {})}
                            self.input.key_combo(combo, times=1)
                    else:
                        self.input.key_combo(combo, times=n_times)
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}
                return {"ok": True}

            if kind == "hold":
                raw_keys = [str(k) for k in (op.get("keys") or [])]
                for rk in raw_keys:
                    if has_disallowed_key_whitespace(rk):
                        return {"ok": False, "error": f"invalid held key: {rk!r}"}
                keys = [rk.strip(" \t") for rk in raw_keys if rk.strip(" \t")]
                for k in keys:
                    if k.lower() in DISALLOWED_HOLD_KEYS or (hasattr(self.input, "_is_disallowed_hold_key") and self.input._is_disallowed_hold_key(k)):
                        return {"ok": False, "error": f"refused: {k} is not a key to hold"}
                if is_quit_hold(keys, getattr(self.input, "held_keys", ()), linux_quit=True) or any(
                    hasattr(self.input, "_is_quit_keycode_with_held") and self.input._is_quit_keycode_with_held(k, set(keys) | set(getattr(self.input, "held_keys", ())))
                    for k in keys
                ):
                    return {"ok": False, "error": "refused: cmd+q is blocked; use cmd+w to close window/tab"}
                eff_hseq = my_hseq if my_hseq > 0 else (int(getattr(self.input, "_hold_seq", 0)) + 1)
                self.input.set_hold(keys, expected_abort_seq=(snap_ab if keys else None), hold_seq=eff_hseq)
                return {"ok": True}

            if kind == "scroll":
                if "dy" not in op:
                    return {"ok": False, "error": "missing required integer 'dy' field"}
                dy_l, dy_err_l = parse_strict_int(op.get("dy"), field="dy")
                if dy_err_l or dy_l is None:
                    return {"ok": False, "error": dy_err_l or "invalid scroll dy"}
                x, y = op.get("x"), op.get("y")
                if "id" in op:
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                    el = self._find_element(op["id"], expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                    if not el:
                        return {"ok": False, "error": f"element {op['id']} not found"}
                    x, y = el["x"], el["y"]
                if dy_l == 0:
                    return {"ok": True, "dy": 0}
                bp_s_kw = {"before_press": _check_pid} if (expect_pid and getattr(self.input, "_supports_before_press", False)) else {}
                if expect_pid and not bp_s_kw:
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                self.input.scroll(dy_l, float(x) if x is not None else None, float(y) if y is not None else None, **bp_s_kw)
                return {"ok": True}

            if kind == "drag":
                path = op.get("path") or []
                if not path:
                    return {"ok": False, "error": "empty drag path"}
                bp_d_kw = {"before_press": _check_pid} if (expect_pid and getattr(self.input, "_supports_before_press", False)) else {}
                if expect_pid and not bp_d_kw:
                    pid_err = _check_pid()
                    if pid_err:
                        return {"ok": False, "error": pid_err}
                try:
                    drag_ab_kw = {"expected_abort_seq": snap_ab} if getattr(self.input, "_supports_before_press", False) else {}
                    held = self.input.drag(path, step_us=int(op.get("step_us") or 4000), hold=bool(op.get("hold")), **bp_d_kw, **drag_ab_kw)
                except Exception as exc_dg:
                    return {"ok": False, "error": str(exc_dg), "mouse_down": bool(getattr(self.input, "mouse_down", False))}
                return {"ok": True, "held": held, "mouse_down": bool(held)}

            if kind == "release":
                self.input.release()
                return {"ok": True, "held": False}

            if kind == "select":
                pid_err = _check_pid()
                if pid_err:
                    return {"ok": False, "error": pid_err}
                el = self._find_element(op.get("id"), expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                if not el:
                    return {"ok": False, "error": "select target not found"}
                bp_sel_kw = {"before_press": _check_pid} if (expect_pid and getattr(self.input, "_supports_before_press", False)) else {}
                if "to_id" in op:
                    to_eid, to_err = parse_element_id(op.get("to_id"), field="to_id")
                    if to_err or to_eid is None:
                        return {"ok": False, "error": to_err or "invalid select to_id"}
                    to_el = self._find_element(to_eid, expect_pid=expect_pid, expect_obs_gen=expect_obs_gen)
                    if not to_el:
                        return {"ok": False, "error": f"select endpoint element {to_eid} not found"}
                    try:
                        sel_ab_kw = {"expected_abort_seq": snap_ab} if getattr(self.input, "_supports_before_press", False) else {}
                        self.input.drag(
                            [[float(el["x"]), float(el["y"])], [float(to_el["x"]), float(to_el["y"])]],
                            hold=False,
                            **bp_sel_kw,
                            **sel_ab_kw,
                        )
                    except Exception as exc_sel:
                        return {"ok": False, "error": str(exc_sel), "mouse_down": bool(getattr(self.input, "mouse_down", False))}
                    return {"ok": True}
                self.input.click(float(el["x"]), float(el["y"]), clicks=3, **bp_sel_kw)
                return {"ok": True}

            if kind == "open":
                app = " ".join(str(op.get("app") or "").strip().split())
                if not app:
                    return {"ok": False, "error": "missing app name"}
                cmd = _COMMON_APPS.get(app.lower(), app.lower())
                cmd_parts = cmd.split()
                if shutil.which(cmd_parts[0]):
                    prev_info = _active_window_info(getattr(self, "display", None))
                    prev_pid_o = int((prev_info or {}).get("pid") or 0)
                    prev_app_o = str((prev_info or {}).get("app") or "").strip().lower()
                    prev_win_o = str((prev_info or {}).get("window") or (prev_info or {}).get("title") or "").strip()
                    proc = subprocess.Popen(cmd_parts, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    app_low_o = app.lower()
                    bin_low_o = cmd_parts[0].lower()

                    sub_mode_tokens = [
                        arg.lstrip("-").strip().lower()
                        for arg in cmd_parts[1:]
                        if arg.startswith("-") and arg.lstrip("-").strip().isalpha()
                    ]

                    def _title_tail_tokens(win_str: str) -> set[str]:
                        low_w = win_str.strip().lower()
                        has_sep = False
                        tail = low_w
                        for sep_t in (" - ", " — ", " – "):
                            if sep_t in tail:
                                tail = tail.rsplit(sep_t, 1)[-1].strip()
                                has_sep = True
                        # Strip parenthetical status annotations (e.g. `(View)`, `(Read-Only)`) from the app suffix!
                        cleaned_chars: list[str] = []
                        paren_depth = 0
                        for ch_p in tail:
                            if ch_p == "(":
                                paren_depth += 1
                            elif ch_p == ")":
                                paren_depth = max(0, paren_depth - 1)
                            elif paren_depth == 0:
                                cleaned_chars.append(ch_p)
                        tail_clean = "".join(cleaned_chars).strip()
                        toks: set[str] = set()
                        cur_tok = ""
                        for ch_t in tail_clean:
                            if ch_t.isalnum():
                                cur_tok += ch_t
                            elif cur_tok:
                                toks.add(cur_tok)
                                cur_tok = ""
                        if cur_tok:
                            toks.add(cur_tok)
                        # Without a ` - ` app suffix separator, a multi-word document title (e.g. `Writer notes.ods`)
                        # MUST NOT satisfy a sub-mode check (only an exact single-token mode title may match!).
                        if not has_sep and len(toks) > 1:
                            return set()
                        return toks

                    def _linux_app_matches(info_now: dict[str, Any] | None) -> bool:
                        if not isinstance(info_now, dict):
                            return False
                        cur_pid_o = int(info_now.get("pid") or 0)
                        cur_app_s = str(info_now.get("app") or "").strip().lower()
                        cur_win_o = str(info_now.get("window") or info_now.get("title") or "").strip()
                        cur_win_low = cur_win_o.lower()
                        # Generic sub-mode check for ANY multi-mode launcher command (`bin --mode`):
                        # require ALL requested mode flags to appear in the unparenthesized app-suffix tail!
                        if sub_mode_tokens and app_low_o != bin_low_o:
                            if not (cur_pid_o > 0 and getattr(proc, "pid", None) and cur_pid_o == int(proc.pid)) and cur_app_s not in (app_low_o, bin_low_o):
                                return False
                            tail_toks = _title_tail_tokens(cur_win_o)
                            return bool(tail_toks) and all(sm in tail_toks for sm in sub_mode_tokens)
                        if cur_pid_o > 0 and getattr(proc, "pid", None) and cur_pid_o == int(proc.pid):
                            return True
                        if cur_app_s == app_low_o:
                            return True
                        if cur_app_s == bin_low_o:
                            if prev_pid_o > 0 and cur_pid_o > 0 and cur_pid_o == prev_pid_o:
                                return bool(app_low_o and app_low_o in cur_win_low and app_low_o not in prev_win_o.lower())
                            changed_win = (
                                (prev_pid_o > 0 and cur_pid_o > 0 and cur_pid_o != prev_pid_o)
                                or (prev_app_o and cur_app_s != prev_app_o)
                                or (not prev_pid_o and not prev_app_o)
                            )
                            return changed_win
                        return False

                    deadline_o = time.monotonic() + 1.0
                    matched_info: dict[str, Any] | None = None
                    last_info: dict[str, Any] | None = None
                    while True:
                        rc = proc.poll()
                        if rc is not None and rc != 0:
                            return {"ok": False, "error": f"app {app!r} launcher exited with code {rc}"}
                        last_info = _active_window_info(getattr(self, "display", None))
                        if _linux_app_matches(last_info):
                            matched_info = last_info
                            break
                        if time.monotonic() >= deadline_o:
                            break
                        time.sleep(0.08)
                    if matched_info is None:
                        front_name = str((last_info or {}).get("app") or "none")
                        return {"ok": False, "error": f"app {app!r} did not come to front (front: {front_name})"}
                    self.invalidate_elements()
                    return {
                        "ok": True,
                        "pid": int(matched_info.get("pid") or 0),
                        "app": str(matched_info.get("app") or app),
                    }
                return {"ok": False, "error": f"app {app!r} not installed"}

            if kind == "url":
                url = str(op.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    url = "https://" + url
                opener = shutil.which("xdg-open") or shutil.which("google-chrome") or shutil.which("chromium")
                if opener:
                    subprocess.Popen([opener, url], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return {"ok": True}
                return {"ok": False, "error": "no browser opener available"}

            if kind == "mark":
                return {"ok": True}

            if kind == "capture_window":
                return {"ok": False, "error": "capture_window is not supported on Linux X11 backend"}

            return {"ok": False, "error": f"unsupported op: {kind}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:200]}
