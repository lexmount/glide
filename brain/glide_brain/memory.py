"""Persistent episodic computer memory (append-only timeline + bounded keyframe archive).

Supports on-demand `recall` queries (`last 2m`, `turns 1-5`, `all_speech`,
`HH:MM:SS HH:MM:SS`, `start`, or keyword search) using pure structural parsing
(zero regexes).
"""

from __future__ import annotations

import base64
import collections
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .text_utils import tokenize_words


@dataclass
class MemoryEntry:
    seq: int
    wall_t: float
    mono_t: float
    kind: str  # "speech" | "action" | "obs" | "memo" | "system"
    text: str
    image_b64: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ts_str(self) -> str:
        return time.strftime("%H:%M:%S", time.localtime(self.wall_t))


@dataclass
class RecallResult:
    query: str
    lines: list[str]
    images: list[tuple[str, str]]  # (label, b64_jpeg)

    def format_text(self) -> str:
        if not self.lines:
            return f"[recall {self.query!r}: no matching entries]"
        return f"[recall {self.query!r}: {len(self.lines)} entries, {len(self.images)} keyframe(s)]\n" + "\n".join(self.lines)


def _parse_last_seconds(q: str) -> float | None:
    parts = q.lower().split()
    if len(parts) < 2 or parts[0] != "last":
        return None
    rest = "".join(parts[1:])
    idx = 0
    while idx < len(rest) and (rest[idx].isdigit() or rest[idx] == "."):
        idx += 1
    if idx == 0:
        return None
    try:
        val = float(rest[:idx])
    except ValueError:
        return None
    unit = rest[idx:]
    if unit in ("s", "sec", "secs"):
        return val
    if unit in ("m", "min", "mins"):
        return val * 60.0
    return None


def _parse_seq_range(q: str) -> tuple[int, int] | None:
    low = q.lower().strip()
    for prefix in ("turns", "turn", "seq"):
        if low.startswith(prefix):
            rest = low[len(prefix) :].strip()
            for sep in ("-", "–", ":"):
                if sep in rest:
                    a, b = rest.split(sep, 1)
                    if a.strip().isdigit() and b.strip().isdigit():
                        return int(a.strip()), int(b.strip())
    return None


def _is_hms(s: str) -> bool:
    parts = s.split(":")
    return len(parts) == 3 and all(len(p) == 2 and p.isdigit() for p in parts)


def _parse_time_range(q: str) -> tuple[str, str] | None:
    toks = [t for t in q.replace("-", " ").split() if t.lower() != "to"]
    if len(toks) == 2 and _is_hms(toks[0]) and _is_hms(toks[1]):
        return toks[0], toks[1]
    return None


class HistoryStore:
    """Append-only episodic store with bounded in-memory keyframes and optional disk archive."""

    def __init__(self, archive_dir: Path | str | None = None, *, max_entries: int = 800, max_images: int = 80) -> None:
        self.archive_dir = Path(archive_dir) if archive_dir else None
        self.entries: collections.deque[MemoryEntry] = collections.deque(maxlen=max_entries)
        self._image_seqs: collections.deque[int] = collections.deque(maxlen=max_images)
        self._seq = 0
        if self.archive_dir:
            (self.archive_dir / "frames").mkdir(parents=True, exist_ok=True)
            self._log_path = self.archive_dir / "history.txt"
        else:
            self._log_path = None

    def add(
        self,
        kind: str,
        text: str,
        *,
        image_b64: str | None = None,
        mono_t: float | None = None,
        wall_t: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        self._seq += 1
        now_m = time.monotonic() if mono_t is None else mono_t
        now_w = time.time() if wall_t is None else wall_t
        stored_b64 = image_b64
        if image_b64:
            if self.archive_dir:
                fp = self.archive_dir / "frames" / f"{self._seq:05d}.jpg"
                try:
                    fp.write_bytes(base64.b64decode(image_b64))
                except Exception:
                    pass
            if len(self._image_seqs) == self._image_seqs.maxlen:
                evict_seq = self._image_seqs[0]
                for e in self.entries:
                    if e.seq == evict_seq:
                        e.image_b64 = None
                        break
            self._image_seqs.append(self._seq)
        entry = MemoryEntry(
            seq=self._seq,
            wall_t=now_w,
            mono_t=now_m,
            kind=kind,
            text=text.strip(),
            image_b64=stored_b64,
            meta=meta or {},
        )
        self.entries.append(entry)
        if self._log_path:
            try:
                with self._log_path.open("a", encoding="utf-8") as fp:
                    fp.write(f"#{entry.seq} [{entry.ts_str}] ({entry.kind}) {entry.text}\n")
            except OSError:
                pass
        return entry

    def _load_image(self, entry: MemoryEntry) -> str | None:
        if entry.image_b64:
            return entry.image_b64
        if self.archive_dir:
            fp = self.archive_dir / "frames" / f"{entry.seq:05d}.jpg"
            if fp.is_file():
                try:
                    return base64.b64encode(fp.read_bytes()).decode("ascii")
                except OSError:
                    return None
        return None

    def ledger(self, *, max_speech: int = 16, max_events: int = 12) -> str:
        """Compact rolling timeline of speech cues and key visual/action milestones."""
        speeches = [e for e in self.entries if e.kind == "speech"][-max_speech:]
        parts = []
        if speeches:
            parts.append(
                "Spoken timeline (chronological; newer revisions override earlier ones):\n"
                + "\n".join(f"  #{e.seq} [{e.ts_str}] {e.text}" for e in speeches)
            )
        obs_count = sum(1 for e in self.entries if e.kind == "obs")
        if self.entries:
            first_ts = self.entries[0].ts_str
            last_ts = self.entries[-1].ts_str
            parts.append(
                f"History archive: #{self.entries[0].seq}..#{self.entries[-1].seq} "
                f"({first_ts}..{last_ts}, {obs_count} saved screens; use recall action to inspect earlier screens/events)."
            )
        return "\n".join(parts)

    def recall(self, query: str, *, max_frames: int = 3) -> RecallResult:
        """Retrieve historical entries and up to `max_frames` keyframes matching `query`."""
        q = (query or "").strip()
        all_entries = list(self.entries)
        matched: list[MemoryEntry] = []

        if not q or q.lower() in ("all_speech", "speech"):
            matched = [e for e in all_entries if e.kind == "speech"][-30:]
        elif (secs := _parse_last_seconds(q)) is not None:
            cutoff = time.monotonic() - secs
            matched = [e for e in all_entries if e.mono_t >= cutoff] or all_entries[-8:]
        elif (seq_rng := _parse_seq_range(q)) is not None:
            lo, hi = seq_rng
            matched = [e for e in all_entries if lo <= e.seq <= hi]
        elif (ts_rng := _parse_time_range(q)) is not None:
            t1, t2 = ts_rng
            matched = [e for e in all_entries if t1 <= e.ts_str <= t2]
        elif q.lower() in ("start", "beginning", "initial", "first"):
            matched = all_entries[:18]
        else:
            words = [w for w in tokenize_words(q) if len(w) >= 2]
            if words:
                matched = [e for e in all_entries if any(w in e.text.lower() for w in words)]
            if not matched:
                matched = all_entries[-20:]

        img_entries = [
            e
            for e in matched
            if e.image_b64 is not None
            or (self.archive_dir and (self.archive_dir / "frames" / f"{e.seq:05d}.jpg").is_file())
        ]
        chosen: list[MemoryEntry] = []
        if img_entries and max_frames > 0:
            if len(img_entries) <= max_frames:
                chosen = img_entries
            else:
                idxs = sorted({round(i * (len(img_entries) - 1) / (max_frames - 1)) for i in range(max_frames)})
                chosen = [img_entries[i] for i in idxs]

        images: list[tuple[str, str]] = []
        for e in chosen:
            b64 = self._load_image(e)
            if b64:
                images.append((f"#{e.seq} [{e.ts_str}] {e.text[:60]}", b64))
        lines = [f"#{e.seq} [{e.ts_str}] ({e.kind}) {e.text[:200]}" for e in matched[-40:]]
        return RecallResult(query=q, lines=lines, images=images)
