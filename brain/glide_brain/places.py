"""How a model says where something is on the picture.

Glide counts in pixels of the screenshot it sent. Some models were trained to
count from 0 to 1000 across and down the picture, whatever its size:
- coords = "1000": they write x and y like the others, only on that scale;
- coords = "point": Doubao. Asked for {"x": .., "y": ..} it breaks the JSON in
  up to nine replies out of ten ({"x": 245 295}); its own notation, a string
  "<point>245 295</point>", it gets right every time. So it is asked for that.
  It also takes a positive dy for down, however it is told: it says up or down.
Everything is turned into pixels here; the rest of Glide knows only those."""

from __future__ import annotations

import re

NUM = re.compile(r"-?\d+(?:\.\d+)?")

# The driver's prompt in Doubao's notation: (as written for pixels, as written for points).
POINT = [
    ("清单里没有的用截图像素坐标 x,y）", "清单里没有的用它在截图上的位置 at，写成 \"<point>横 纵</point>\"，横向从左到右、纵向从上到下都是 0 到 1000）"),
    ('{"type": "click", "x": 0, "y": 0}', '{"type": "click", "at": "<point>0 0</point>"}'),
    ("也可以给 x,y；", "也可以给 at；"),
    ('{"type": "scroll", "id": 3, "dy": -5}（或 x,y 指明在哪个区域滚；负数向下，5 约半屏，要直接到底给 -200）',
     '{"type": "scroll", "id": 3, "dir": "down", "lines": 5}（或 at 指明在哪个区域滚；dir 是 down 往下看、up 往上看，5 行约半屏，要直接到底给 200）'),
    ('"path": [[x, y], [x, y]]', '"path": ["<point>x y</point>", "<point>x y</point>"]'),
    ('{"ellipse": [cx, cy, rx, ry], "arc"', '{"ellipse": ["<point>左上角</point>", "<point>右下角</point>"], "arc"'),
    ('{"points": [[x, y], …]', '{"points": ["<point>x y</point>", …]'),
    ('{"type": "hover", "id": 3} 或给 x,y', '{"type": "hover", "id": 3} 或给 at'),
    ('"text": "说明"} 或给 x,y', '"text": "说明"} 或给 at'),
]
CARRY = [('"now": [它现在的中心 x, y], "to": [要它到的中心 x, y]',
          '"now": "<point>它现在的中心</point>", "to": "<point>要它到的中心</point>"')]


def scaled(spec: dict) -> bool:
    return str(spec.get("coords") or "") in ("1000", "point")


def reword(text: str, spec: dict, table: list[tuple[str, str]] = POINT) -> str:
    if spec.get("coords") == "point":
        for a, b in table:
            text = text.replace(a, b)
    return text


def _pair(v) -> list[float] | None:
    """[245, 295], "<point>245 295</point>", ["<point>…"] or {"x": .., "y": ..}."""
    if isinstance(v, dict):
        v = [v.get("x"), v.get("y")]
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    n = NUM.findall(v if isinstance(v, str) else " ".join(map(str, v)) if isinstance(v, (list, tuple)) else "")
    return [float(n[0]), float(n[1])] if len(n) >= 2 else None


def to_pixels(act: dict, shot: dict) -> dict:
    """One action as the model wrote it, with every place in screenshot pixels."""
    kx, ky = shot["width"] / 1000, shot["height"] / 1000

    def px(v) -> list[float] | None:
        p = _pair(v)
        return [round(p[0] * kx, 1), round(p[1] * ky, 1)] if p else None

    out = {k: v for k, v in act.items() if k not in ("at", "x", "y", "dir", "lines")}
    if act.get("dir") in ("down", "up"):
        out["dy"] = abs(int(float(act.get("lines") or act.get("dy") or 5))) * (-1 if act["dir"] == "down" else 1)
    spot = act.get("at") if act.get("at") is not None else [act["x"], act.get("y")] if act.get("x") is not None else None
    if spot is not None and act.get("id") is None and (p := px(spot)):
        out["x"], out["y"] = p
    for k in ("now", "to"):
        if act.get(k) is not None and (p := px(act[k])):
            out[k] = p
    if isinstance(act.get("path"), list):
        out["path"] = [p for p in map(px, act["path"]) if p]
    if isinstance(act.get("strokes"), list):
        out["strokes"] = [_stroke(s, px, kx, ky) for s in act["strokes"] if isinstance(s, dict)]
    if act.get("type") == "repeat" and isinstance(act.get("do"), dict):
        out["do"] = to_pixels(act["do"], shot)
    if act.get("type") == "zoom" and isinstance(act.get("rect"), list) and len(act["rect"]) == 4:
        rx, ry, rw, rh = (float(v) for v in act["rect"])
        out["rect"] = [round(rx * kx, 1), round(ry * ky, 1), round(rw * kx, 1), round(rh * ky, 1)]
    return out


def _stroke(s: dict, px, kx: float, ky: float) -> dict:
    s = dict(s)
    e = s.get("ellipse")
    if isinstance(e, list) and len(e) == 2 and all(map(px, e)):  # two corners
        (x0, y0), (x1, y1) = map(px, e)
        s["ellipse"] = [(x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2]
    elif isinstance(e, list) and len(e) >= 4:
        s["ellipse"] = [float(v) * k for v, k in zip(e, (kx, ky, kx, ky))]
    if isinstance(s.get("points"), list):
        s["points"] = [p for p in map(px, s["points"]) if p]
    return s


def as_told(act: dict, shot: dict | None, spec: dict) -> dict:
    """An action in pixels, written the way this model writes places."""
    if not shot or not scaled(spec):
        return act
    kx, ky = 1000 / shot["width"], 1000 / shot["height"]

    def back(p) -> str | list[int]:
        q = [round(p[0] * kx), round(p[1] * ky)]
        return f"<point>{q[0]} {q[1]}</point>" if spec.get("coords") == "point" else q

    out = dict(act)
    if out.get("x") is not None and out.get("y") is not None:
        at = back([out.pop("x"), out.pop("y")])
        out.update({"at": at} if isinstance(at, str) else {"x": at[0], "y": at[1]})
    if isinstance(out.get("path"), list):
        out["path"] = [back(p) for p in out["path"]]
    return out
