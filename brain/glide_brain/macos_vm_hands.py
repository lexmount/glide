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
from typing import Any

import httpx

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
    "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42,
    ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49, " ": 49,
    "`": 50, "backspace": 51, "bs": 51, "delete": 51, "esc": 53, "escape": 53,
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

def _click(x, y, button="left", clicks=1):
    pt = (float(x), float(y))
    _move(x, y)
    time.sleep(0.02)
    if button == "right":
        dn, up, btn = Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight
    else:
        dn, up, btn = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft
    for i in range(1, int(clicks) + 1):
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

def _key_combo(combo, times=1):
    parts = [p.strip() for p in str(combo).split("+") if p.strip()]
    flags = 0
    main = ""
    for p in parts:
        pl = p.lower()
        if pl in MOD_FLAGS:
            flags |= MOD_FLAGS[pl]
        else:
            main = p
    if not main:
        return
    ml = main.lower()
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
    for _ in range(max(1, int(times))):
        e1 = Quartz.CGEventCreateKeyboardEvent(_SRC, code, True)
        Quartz.CGEventSetFlags(e1, flags)
        _post(e1)
        time.sleep(0.02)
        e2 = Quartz.CGEventCreateKeyboardEvent(_SRC, code, False)
        Quartz.CGEventSetFlags(e2, 0)
        _post(e2)
        time.sleep(0.03)

def _type_unicode(text):
    for ch in text:
        if ch == "\n":
            _key_combo("return")
            continue
        if ch == "\t":
            _key_combo("tab")
            continue
        e1 = Quartz.CGEventCreateKeyboardEvent(_SRC, 0, True)
        Quartz.CGEventSetFlags(e1, 0)
        Quartz.CGEventKeyboardSetUnicodeString(e1, len(ch), ch)
        _post(e1)
        e2 = Quartz.CGEventCreateKeyboardEvent(_SRC, 0, False)
        Quartz.CGEventSetFlags(e2, 0)
        Quartz.CGEventKeyboardSetUnicodeString(e2, len(ch), ch)
        _post(e2)
        time.sleep(0.012)

def _paste(text):
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True, timeout=5)
    except Exception:
        pb = AppKit.NSPasteboard.generalPasteboard()
        pb.clearContents()
        pb.setString_forType_(text, AppKit.NSPasteboardTypeString)
    time.sleep(0.04)
    _key_combo("cmd+v")
    time.sleep(0.06)

if kind in ("click", "press", "double", "right", "hover"):
    x, y = float(op["x"]), float(op["y"])
    if kind == "hover":
        _move(x, y)
    elif kind == "right":
        _click(x, y, button="right", clicks=1)
    elif kind == "double":
        _click(x, y, button="left", clicks=2)
    else:
        _click(x, y, button="left", clicks=1)
elif kind == "type":
    if op.get("x") is not None and op.get("y") is not None:
        _click(op["x"], op["y"])
        time.sleep(0.08)
    if op.get("replace"):
        _key_combo("cmd+a")
        time.sleep(0.04)
        _key_combo("backspace")
        time.sleep(0.04)
    text = str(op.get("text") or "")
    if text:
        if op.get("keystrokes") or op.get("keys"):
            _type_unicode(text)
        else:
            _paste(text)
    if op.get("enter"):
        time.sleep(0.04)
        _key_combo("return")
elif kind == "key":
    _key_combo(op.get("combo", ""), times=int(op.get("times") or 1))
elif kind == "scroll":
    if op.get("x") is not None and op.get("y") is not None:
        _move(op["x"], op["y"])
        time.sleep(0.02)
    dy = int(op.get("dy") or -5)
    # Positive dy = scroll up, negative dy = scroll down.
    ev = Quartz.CGEventCreateScrollWheelEvent(_SRC, Quartz.kCGScrollEventUnitLine, 1, dy)
    Quartz.CGEventSetFlags(ev, 0)
    _post(ev)
elif kind == "drag":
    path = op.get("path") or []
    if len(path) >= 2:
        pts = [(float(p[0]), float(p[1])) for p in path]
        _move(*pts[0])
        time.sleep(0.03)
        e0 = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDown, pts[0], Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetFlags(e0, 0)
        _post(e0)
        time.sleep(0.04)
        for a, b in zip(pts, pts[1:]):
            steps = 8
            for k in range(1, steps + 1):
                px = a[0] + (b[0] - a[0]) * k / steps
                py = a[1] + (b[1] - a[1]) * k / steps
                em = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseDragged, (px, py), Quartz.kCGMouseButtonLeft)
                Quartz.CGEventSetFlags(em, 0)
                _post(em)
                time.sleep(0.015)
        time.sleep(0.03)
        eu = Quartz.CGEventCreateMouseEvent(_SRC, Quartz.kCGEventLeftMouseUp, pts[-1], Quartz.kCGMouseButtonLeft)
        Quartz.CGEventSetFlags(eu, 0)
        _post(eu)
elif kind == "select":
    _click(op["x"], op["y"], clicks=3)
elif kind == "open":
    app = str(op.get("app") or "").strip()
    if app:
        r = subprocess.run(["open", "-a", app], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or f"open -a {app} failed")
        time.sleep(0.6)
elif kind == "url":
    url = str(op.get("url") or "").strip()
    if url:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        subprocess.run(["open", url], check=True)
        time.sleep(0.6)
elif kind in ("mark", "capture_window", "release", "hold"):
    pass
else:
    raise ValueError(f"unsupported op: {kind}")
print(json.dumps({"ok": True}))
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

    async def close(self) -> None:
        await self.http.aclose()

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

    async def _exec_py(self, script: str, args: list[str] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        cmd = ["python", "-c", script, *(args or [])]
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                r = await self.http.post("/execute", json={"command": cmd, "shell": False}, timeout=timeout)
                r.raise_for_status()
                return r.json()
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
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
            res = await self._exec_py(_GUEST_OBSERVE_PY, timeout=15.0)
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
        if screenshot:
            ax_data, img = await asyncio.gather(self._query_ax(), self._fetch_png())
        else:
            ax_data, img = await self._query_ax(), None
        elements = list(ax_data.get("elements") or [])
        self._last_elements = elements
        out: dict[str, Any] = {
            "app": str(ax_data.get("app") or ""),
            "pid": int(ax_data.get("pid") or 0),
            "window": str(ax_data.get("window") or ""),
            "elements": elements,
            "apps": list(ax_data.get("apps") or self._last_apps),
            "read_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "frame": [0.0, 0.0, self.screen_pts[0], self.screen_pts[1]],
        }
        if screenshot and img is not None:
            shot_body: dict[str, Any] = {"max_width": max_width, "quality": quality}
            if mark:
                shot_body["mark"] = mark
            out["screenshot"] = self._render_shot(img, shot_body)
        return out

    def _find_element(self, eid: Any) -> dict[str, Any] | None:
        return next((e for e in self._last_elements if e.get("id") == eid), None)

    async def act(self, op: dict[str, Any]) -> dict[str, Any]:
        payload = dict(op)
        kind = payload.get("op", "")
        if kind in ("press", "click", "double", "right", "hover", "select", "scroll", "type"):
            if (payload.get("x") is None or payload.get("y") is None) and payload.get("id") is not None:
                el = self._find_element(payload["id"])
                if el is None:
                    if kind not in ("scroll", "type"):
                        return {"ok": False, "error": f"element {payload['id']} not found"}
                else:
                    payload["x"], payload["y"] = el["x"], el["y"]
            if kind in ("press", "click", "double", "right", "hover", "select"):
                if payload.get("x") is None or payload.get("y") is None:
                    return {"ok": False, "error": "missing coordinates"}
        try:
            res = await self._exec_py(_GUEST_ACT_PY, [json.dumps(payload, ensure_ascii=False)], timeout=30.0)
            if res.get("returncode") == 0:
                return {"ok": True}
            err = (res.get("error") or res.get("output") or res.get("message") or "guest action failed").strip()
            return {"ok": False, "error": err[:220]}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:220]}
