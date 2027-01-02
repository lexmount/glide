"""Coordinate normalization between model coordinate scales and screenshot pixels.

Glide operates natively in screenshot pixels. Models trained on 0-1000 scales or
`<point>X Y</point>` syntax are normalized here without regexes.
"""

from __future__ import annotations

import math
from typing import Any

from .text_utils import extract_numbers, parse_strict_int

POINT = [
    ("use screenshot pixel coordinates x,y)", 'use normalized coordinates at as "<point>x y</point>" on a 0..1000 scale)'),
    ('{"type": "click", "x": 0, "y": 0}', '{"type": "click", "at": "<point>0 0</point>"}'),
    ("or x,y;", "or at;"),
    (
        '{"type": "scroll", "id": 3, "dy": -5} (or x,y for region; negative scrolls down, 5 ~ half screen, -200 to bottom)',
        '{"type": "scroll", "id": 3, "dir": "down", "lines": 5} (or at for region; dir is down/up, 5 ~ half screen, 200 to bottom)',
    ),
    ('"path": [[x, y], [x, y]]', '"path": ["<point>x y</point>", "<point>x y</point>"]'),
    ('{"ellipse": [cx, cy, rx, ry], "arc"', '{"ellipse": ["<point>top_left</point>", "<point>bottom_right</point>"], "arc"'),
    ('{"points": [[x, y], ...]', '{"points": ["<point>x y</point>", ...]'),
    ('{"type": "hover", "id": 3} or x,y', '{"type": "hover", "id": 3} or at'),
    ('"text": "note"} or x,y', '"text": "note"} or at'),
]
CARRY = [
    (
        '"now": [current center x, y], "to": [target center x, y]',
        '"now": "<point>current center</point>", "to": "<point>target center</point>"',
    )
]


def scaled(spec: dict) -> bool:
    return str(spec.get("coords") or "") in ("1000", "point")


def reword(text: str, spec: dict, table: list[tuple[str, str]] = POINT) -> str:
    if spec.get("coords") == "point":
        for a, b in table:
            text = text.replace(a, b)
    return text


def _single_coord(v: Any) -> float | None:
    if type(v) is bool or v is None:
        return None
    if isinstance(v, (int, float)):
        try:
            fv = float(v)
        except (ValueError, TypeError, OverflowError):
            return None
        return fv if math.isfinite(fv) else None
    if isinstance(v, str):
        s = v.strip(" \t")
        if not s or "_" in s:
            return None
        try:
            fv = float(s)
        except ValueError:
            return None
        return fv if math.isfinite(fv) else None
    return None


def _pair(v) -> list[float] | None:
    """Parse [245, 295], '<point>245 295</point>', ['<point>…'] or {'x': .., 'y': ..}."""
    if isinstance(v, dict):
        x = _single_coord(v.get("x"))
        y = _single_coord(v.get("y"))
        return [x, y] if (x is not None and y is not None) else None
    if isinstance(v, (list, tuple)):
        if len(v) == 1 and isinstance(v[0], str):
            v = v[0]
        elif len(v) == 2:
            x = _single_coord(v[0])
            y = _single_coord(v[1])
            return [x, y] if (x is not None and y is not None) else None
        else:
            return None
    if isinstance(v, str):
        s = v.strip()
        low = s.lower()
        if low.startswith("<point>") and low.endswith("</point>"):
            s = s[7:-8].strip()
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("[") and s.endswith("]")):
            s = s[1:-1].strip()
        if not s:
            return None
        if "," in s:
            parts = [p.strip() for p in s.split(",")]
            if len(parts) != 2 or not parts[0] or not parts[1]:
                return None
        else:
            parts = s.split()
            if len(parts) != 2:
                return None
        x = _single_coord(parts[0])
        y = _single_coord(parts[1])
        return [x, y] if (x is not None and y is not None) else None
    return None


def _safe_dim(v: Any) -> float | None:
    if type(v) is bool or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except (ValueError, TypeError, OverflowError):
        return None
    return fv if (math.isfinite(fv) and fv > 0.0) else None


def to_pixels(act: dict, shot: dict) -> dict:
    """Convert one action from model coordinate space into screenshot pixels."""
    sw = _safe_dim(shot.get("width") if isinstance(shot, dict) else None)
    sh = _safe_dim(shot.get("height") if isinstance(shot, dict) else None)
    if sw is None or sh is None:
        # Invalid screenshot dimensions MUST NEVER silently pass 0..1000 coords as raw screen pixels!
        out_bad = {k: v for k, v in act.items() if k not in ("at", "x", "y")}
        if act.get("id") is None and ("x" in act or "y" in act or "at" in act):
            out_bad["x"] = None
            out_bad["y"] = None
        for k_pt in ("now", "to"):
            if k_pt in out_bad:
                out_bad[k_pt] = None
        if "path" in out_bad:
            out_bad["path"] = []
        if "strokes" in out_bad:
            out_bad["strokes"] = []
        return out_bad
    kx, ky = sw / 1000.0, sh / 1000.0

    def px(v) -> list[float] | None:
        p = _pair(v)
        if not p:
            return None
        rx, ry = round(p[0] * kx, 1), round(p[1] * ky, 1)
        return [rx, ry] if (math.isfinite(rx) and math.isfinite(ry)) else None

    out = {k: v for k, v in act.items() if k not in ("at", "x", "y", "dir", "lines")}
    if act.get("dir") in ("down", "up"):
        raw_dist = act["lines"] if "lines" in act else (act["dy"] if "dy" in act else None)
        if raw_dist is not None:
            dist_i, dist_err = parse_strict_int(raw_dist, field="lines")
            if not dist_err and dist_i is not None:
                out["dy"] = abs(dist_i) * (-1 if act["dir"] == "down" else 1)
            else:
                out["dy"] = raw_dist
    elif "lines" in act and "dy" not in out:
        out["dy"] = act["lines"]
    has_x = "x" in act
    has_y = "y" in act
    spot = (
        act.get("at")
        if act.get("at") is not None
        else ([act["x"], act["y"]] if act.get("x") is not None and act.get("y") is not None else None)
    )
    if spot is not None and act.get("id") is None and (p := px(spot)):
        out["x"], out["y"] = p
    elif act.get("id") is None:
        # NEVER silently drop an incomplete coordinate (`x` without `y`, or `y` without `x`, or unparseable `at`)!
        if has_x:
            out["x"] = act["x"]
        if has_y:
            out["y"] = act["y"]
        if "at" in act and not has_x and not has_y:
            out["x"] = act["at"]
            out["y"] = None
    for k in ("now", "to"):
        if act.get(k) is not None and (p := px(act[k])):
            out[k] = p
    if isinstance(act.get("path"), list):
        out["path"] = [p for p in map(px, act["path"]) if p]
    if isinstance(act.get("strokes"), list):
        out["strokes"] = [_stroke(s, px, kx, ky) for s in act["strokes"] if isinstance(s, dict)]
    if act.get("type") == "repeat" and isinstance(act.get("do"), dict):
        out["do"] = to_pixels(act["do"], shot)
    if act.get("type") == "zoom" and isinstance(act.get("rect"), list) and len(act.get("rect")) == 4:
        rx, ry, rw, rh = (float(v) for v in act["rect"])
        out["rect"] = [round(rx * kx, 1), round(ry * ky, 1), round(rw * kx, 1), round(rh * ky, 1)]
    return out


def _stroke(s: dict, px, kx: float, ky: float) -> dict:
    s = dict(s)
    e = s.get("ellipse")
    if isinstance(e, list) and len(e) == 2 and all(map(px, e)):
        (x0, y0), (x1, y1) = map(px, e)
        s["ellipse"] = [(x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2]
    elif isinstance(e, list) and len(e) >= 4:
        s["ellipse"] = [float(v) * k for v, k in zip(e, (kx, ky, kx, ky))]
    if isinstance(s.get("points"), list):
        s["points"] = [p for p in map(px, s["points"]) if p]
    return s


def as_told(act: dict, shot: dict | None, spec: dict) -> dict:
    """Express a pixel-space action back in the model's coordinate notation."""
    if not shot or not scaled(spec):
        return act
    sw = _safe_dim(shot.get("width") if isinstance(shot, dict) else None)
    sh = _safe_dim(shot.get("height") if isinstance(shot, dict) else None)
    if sw is None or sh is None:
        return act
    kx, ky = 1000.0 / sw, 1000.0 / sh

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
