"""Timestamped frame ring buffer and zero-copy shared-memory frame stream.

Combines:
- Freefall's change-gated timestamped frame ring buffer + diff_box motion region
  (enables audio-visual onset alignment: "which frame was visible at t_speech?").
- Shared 4-slot mmap frame ring buffer (enables 30-60 FPS zero-copy streaming
  to sandboxed local vision controllers with scene-change verification).
"""

from __future__ import annotations

import collections
import mmap
import os
import struct
import threading
import time
from dataclasses import dataclass

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    np = None  # type: ignore[assignment]

SLOTS = 16  # 15 frames (~250-500 ms at 30-60 FPS) of headroom for concurrent readers and drags
HEAD = struct.Struct("<QII")  # seq, width, height
SCENE_CHANGE = 0.45


def changed_share(before: np.ndarray, after: np.ndarray, threshold: int = 28) -> float:
    """Fraction of pixels whose max RGB channel delta exceeds `threshold`."""
    if before.shape != after.shape:
        return 1.0
    return float((np.abs(after.astype(np.int16) - before.astype(np.int16)).max(axis=2) > threshold).mean())


def diff_box(
    prev: np.ndarray | None, cur: np.ndarray, threshold: int = 24
) -> tuple[float, tuple[int, int, int, int] | None]:
    """(changed_fraction 0..1, (x1, y1, x2, y2) in cur pixels) between two RGB frames."""
    if prev is None or prev.shape != cur.shape:
        h, w = cur.shape[:2]
        return 1.0, (0, 0, w, h)
    # Downsample by stride for <1 ms motion detection.
    h, w = cur.shape[:2]
    step = max(1, w // 160)
    a = prev[::step, ::step].astype(np.int16)
    b = cur[::step, ::step].astype(np.int16)
    mask = np.abs(b - a).max(axis=2) > threshold
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0.0, None
    frac = float(xs.size) / float(mask.size)
    x1 = int(xs.min()) * step
    y1 = int(ys.min()) * step
    x2 = min(w, int(xs.max() + 1) * step)
    y2 = min(h, int(ys.max() + 1) * step)
    return frac, (x1, y1, x2, y2)


@dataclass
class BufferedFrame:
    seq: int
    mono_t: float
    wall_t: float
    rgb: np.ndarray
    changed_frac: float = 0.0
    motion_box: tuple[int, int, int, int] | None = None


class FrameRingBuffer:
    """Thread-safe rolling buffer of timestamped RGB frames on a monotonic clock."""

    def __init__(self, maxlen: int = 180, min_interval_s: float = 0.08) -> None:
        self._buf: collections.deque[BufferedFrame] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._min_interval_s = min_interval_s
        self._last_mono = 0.0
        self._seq = 0

    def push(self, rgb: np.ndarray, *, mono_t: float | None = None, wall_t: float | None = None, force: bool = False) -> BufferedFrame | None:
        now_m = time.monotonic() if mono_t is None else mono_t
        now_w = time.time() if wall_t is None else wall_t
        with self._lock:
            prev = self._buf[-1].rgb if self._buf else None
            if not force and prev is not None and (now_m - self._last_mono) < self._min_interval_s:
                return None
            frac, box = diff_box(prev, rgb)
            # Always keep at least one heartbeat frame every 1.0s even if static.
            if not force and prev is not None and frac < 0.0005 and (now_m - self._last_mono) < 1.0:
                return None
            self._seq += 1
            self._last_mono = now_m
            item = BufferedFrame(
                seq=self._seq,
                mono_t=now_m,
                wall_t=now_w,
                rgb=rgb.copy(),
                changed_frac=frac,
                motion_box=box,
            )
            self._buf.append(item)
            return item

    def latest(self) -> BufferedFrame | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def recent(self, count: int = 4) -> list[BufferedFrame]:
        with self._lock:
            return list(self._buf)[-count:]

    def frame_at(self, target_mono_t: float, *, max_skew_s: float = 2.0) -> BufferedFrame | None:
        """Return the frame closest in time to `target_mono_t` (for A/V cue grounding)."""
        with self._lock:
            if not self._buf:
                return None
            best = min(self._buf, key=lambda f: abs(f.mono_t - target_mono_t))
            if abs(best.mono_t - target_mono_t) > max_skew_s:
                return None
            return best

    def frames_around(
        self,
        target_mono_t: float,
        offsets: tuple[float, ...] = (-0.35, 0.0, 0.35),
        max_skew_s: float = 2.0,
    ) -> list[tuple[float, BufferedFrame]]:
        """Return deduplicated frames closest to `target_mono_t + offset` for each offset."""
        out: list[tuple[float, BufferedFrame]] = []
        seen: set[int] = set()
        for dt in offsets:
            f = self.frame_at(target_mono_t + dt, max_skew_s=max_skew_s)
            if f is not None and f.seq not in seen:
                seen.add(f.seq)
                out.append((round(f.mono_t - target_mono_t, 2), f))
        return out

    def motion_summary(self, window_s: float = 1.5) -> dict:
        """Summarize recent screen dynamics (steady vs continuous motion + motion bbox)."""
        now = time.monotonic()
        with self._lock:
            window = [f for f in self._buf if now - f.mono_t <= window_s]
        if len(window) < 2:
            return {"samples": len(window), "moving": False, "active_frac": 0.0, "box": None}
        active = [f for f in window[1:] if f.changed_frac > 0.002]
        boxes = [f.motion_box for f in active if f.motion_box]
        merged = None
        if boxes:
            merged = (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            )
        mean_change = sum(f.changed_frac for f in window[1:]) / max(1, len(window) - 1)
        return {
            "samples": len(window),
            "moving": len(active) >= max(2, (len(window) - 1) // 2),
            "active_frac": round(mean_change, 4),
            "box": merged,
        }


class SharedFrameWriter:
    """Writes RGB frames to an mmap ring buffer readable by sandboxed workers."""

    def __init__(self, path: str, width: int, height: int) -> None:
        self.path = path
        self.size = width * height * 3
        self.seq = 0
        self.shape = (width, height)
        tmp = path + ".new"
        with open(tmp, "wb") as fp:
            fp.write(HEAD.pack(0, width, height))
            fp.truncate(HEAD.size + SLOTS * (8 + self.size))
        os.chmod(tmp, 0o644)
        self._fp = open(tmp, "r+b")
        self.map = mmap.mmap(self._fp.fileno(), 0)
        os.replace(tmp, path)

    def write(self, rgb: np.ndarray, at: float) -> int:
        start = HEAD.size + (self.seq + 1) % SLOTS * (8 + self.size)
        struct.pack_into("<d", self.map, start, at)
        self.map[start + 8 : start + 8 + self.size] = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
        self.seq += 1
        HEAD.pack_into(self.map, 0, self.seq, *self.shape)
        return self.seq

    def close(self) -> None:
        try:
            self.map.close()
        finally:
            self._fp.close()


class SharedFrameReader:
    """Lock-free reader for `SharedFrameWriter` mmap ring buffers."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fp = open(path, "rb")
        self.map = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        _, self.width, self.height = HEAD.unpack_from(self.map, 0)
        self.size = self.width * self.height * 3
        self.history: np.ndarray | None = None
        try:
            with open(path + ".background", "rb") as fp:
                stamp = struct.unpack("<d", fp.read(8))[0]
                if 0 <= time.monotonic() - stamp <= 3:
                    rgb = np.fromfile(fp, dtype=np.uint8, count=self.size)
                    if rgb.size == self.size:
                        self.history = rgb.reshape(self.height, self.width, 3)
        except (FileNotFoundError, struct.error):
            pass

    @property
    def seq(self) -> int:
        return HEAD.unpack_from(self.map, 0)[0]

    def latest(self) -> tuple[int, float, np.ndarray]:
        while True:
            seq = self.seq
            if seq == 0:
                time.sleep(0.005)
                continue
            start = HEAD.size + seq % SLOTS * (8 + self.size)
            (at,) = struct.unpack_from("<d", self.map, start)
            rgb = (
                np.frombuffer(self.map, np.uint8, self.size, start + 8)
                .reshape(self.height, self.width, 3)
                .copy()
            )
            if self.seq - seq < SLOTS - 1:
                return seq, at, rgb

    def same_scene(self, source: int) -> bool:
        end = self.seq
        if type(source) is not int or source <= 0 or not 0 <= end - source < SLOTS - 1:
            return False
        if source == end:
            return True
        previews = []
        step_x = max(1, self.width // 80)
        step_y = max(1, self.height // 50)
        # Sample up to 6 evenly spaced frames across source..end so same_scene stays <0.3 ms.
        span = end - source
        if span <= 5:
            seqs = range(source, end + 1)
        else:
            seqs = sorted({source + int(round(i * span / 5)) for i in range(6)})
        for seq in seqs:
            start = HEAD.size + seq % SLOTS * (8 + self.size) + 8
            rgb = np.frombuffer(self.map, np.uint8, self.size, start).reshape(self.height, self.width, 3)
            small = rgb[::step_y, ::step_x]
            if any(changed_share(prior, small) > SCENE_CHANGE for prior in previews):
                return False
            previews.append(small)
        return self.seq == end

    def wait(self, after: int, timeout: float, *, wake=None) -> bool:
        end = time.monotonic() + timeout
        while self.seq == after:
            if time.monotonic() > end or (wake is not None and wake()):
                return False
            time.sleep(0.002)
        return True

    def close(self) -> None:
        try:
            self.map.close()
        finally:
            self._fp.close()


def save_background(path: str, rgb: np.ndarray | None) -> None:
    dest = path + ".background"
    if rgb is None:
        try:
            os.unlink(dest)
        except FileNotFoundError:
            pass
        return
    with open(dest + ".new", "wb") as fp:
        fp.write(struct.pack("<d", time.monotonic()))
        fp.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    os.chmod(dest + ".new", 0o644)
    os.replace(dest + ".new", dest)
