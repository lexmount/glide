"""Close-up region zoom & coordinate ruler overlay (inspired by Opensky's zoom.js & Lexmount CUA cropZoom).

When small icons, dense spreadsheet cells, puzzle boards, or canvas targets are
ambiguous at full-screen resolution, the planner can issue:
    {"type": "zoom", "rect": [x, y, w, h]}
We crop the native full-resolution region, scale it cleanly up to ~960px with
subtle full-screen coordinate ruler ticks along the top/left edges, and attach
it to the next look. Coordinates returned in either close-up space or full-screen
space are mapped accurately back to screen points without drift.
"""

from __future__ import annotations

import base64
import importlib.util
import sys
from dataclasses import dataclass

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    np = None  # type: ignore[assignment]


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def has_cv2() -> bool:
    """True when both OpenCV (`cv2`) and `numpy` can be imported."""
    return _module_available("cv2") and _module_available("numpy")


@dataclass
class ZoomRegion:
    x: int
    y: int
    w: int
    h: int
    screen_w: int
    screen_h: int
    image_b64: str
    out_w: int
    out_h: int

    def to_screen(self, local_x: float, local_y: float) -> tuple[float, float]:
        """Map coordinates in zoomed image pixels back to full-screen pixels."""
        sx = self.x + (float(local_x) / max(1.0, float(self.out_w))) * self.w
        sy = self.y + (float(local_y) / max(1.0, float(self.out_h))) * self.h
        return (
            max(0.0, min(float(self.screen_w - 1), sx)),
            max(0.0, min(float(self.screen_h - 1), sy)),
        )


def make_zoom(
    rgb: np.ndarray,
    rect: list[float],
    *,
    target_max_edge: int = 960,
    draw_ruler: bool = True,
    quality: int = 85,
) -> ZoomRegion:
    """Crop `[x, y, w, h]` in screen pixels, upscale with crisp coordinate ticks."""
    import cv2

    sh, sw = rgb.shape[:2]
    if len(rect) != 4:
        raise ValueError("zoom rect must be [x, y, w, h]")
    rx, ry, rw, rh = (int(round(float(v))) for v in rect)
    rx = max(0, min(sw - 16, rx))
    ry = max(0, min(sh - 16, ry))
    rw = max(16, min(sw - rx, rw))
    rh = max(16, min(sh - ry, rh))

    crop = rgb[ry : ry + rh, rx : rx + rw]
    scale = min(3.5, float(target_max_edge) / float(max(rw, rh)))
    scale = max(1.0, scale)
    out_w = max(1, round(rw * scale))
    out_h = max(1, round(rh * scale))
    img = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)

    if draw_ruler:
        # Draw subtle tick marks labeled in ORIGINAL full-screen pixels so the model
        # can directly read exact full-screen coordinates without arithmetic error.
        step = 20 if max(rw, rh) <= 180 else 50 if max(rw, rh) <= 450 else 100
        first_x = ((rx + step - 1) // step) * step
        for sx in range(first_x, rx + rw, step):
            px = int(round((sx - rx) * scale))
            if 0 <= px < out_w:
                cv2.line(img, (px, 0), (px, 12), (255, 40, 40), 1)
                cv2.putText(img, str(sx), (px + 2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 40, 40), 1, cv2.LINE_AA)
        first_y = ((ry + step - 1) // step) * step
        for sy in range(first_y, ry + rh, step):
            py = int(round((sy - ry) * scale))
            if 16 <= py < out_h:
                cv2.line(img, (0, py), (12, py), (255, 40, 40), 1)
                cv2.putText(img, str(sy), (2, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 40, 40), 1, cv2.LINE_AA)

    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("zoom JPEG encode failed")
    return ZoomRegion(
        x=rx,
        y=ry,
        w=rw,
        h=rh,
        screen_w=sw,
        screen_h=sh,
        image_b64=base64.b64encode(buf.tobytes()).decode("ascii"),
        out_w=out_w,
        out_h=out_h,
    )


def add_coordinate_grid(rgb: np.ndarray, *, step: int = 160, quality: int = 75) -> str:
    """Return a JPEG with light coordinate ruler ticks along the frame borders (0 visual occlusion in center)."""
    import cv2

    img = rgb.copy()
    h, w = img.shape[:2]
    for x in range(step, w, step):
        cv2.line(img, (x, 0), (x, 10), (255, 64, 64), 1)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 64, 64), 1, cv2.LINE_AA)
    for y in range(step, h, step):
        cv2.line(img, (0, y), (10, y), (255, 64, 64), 1)
        cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 64, 64), 1, cv2.LINE_AA)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("grid JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")
