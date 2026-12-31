"""Six per-action latency clocks (ported from Freefall's clock.py).

Tracks end-to-end latency breakdown in milliseconds for every executed action:
  observation   frame captured -> request sent
  transport     request sent -> response headers received
  inference     response headers -> first token / command ready
  dispatch      command ready -> OS input event posted
  app_response  event posted -> first changed screen frame
  feedback      changed frame -> next model request using it
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CLOCKS = ("observation", "transport", "inference", "dispatch", "app_response", "feedback")


class SessionClock:
    """Monotonic session clock shared across screen capture, audio and actions."""

    def __init__(self) -> None:
        self.t0_mono = time.monotonic()
        self.t0_wall = time.time()

    def now(self) -> float:
        return time.monotonic() - self.t0_mono

    def from_mono(self, mono: float) -> float:
        return mono - self.t0_mono

    def wall(self, t: float) -> float:
        return self.t0_wall + t


def _ms(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round((b - a) * 1000.0, 1)


@dataclass
class ActionTiming:
    turn: int
    index: int
    command: str
    frame_t: float | None = None
    request_t: float | None = None
    headers_t: float | None = None
    line_start_t: float | None = None
    line_done_t: float | None = None
    dispatched_t: float | None = None
    app_response_t: float | None = None
    feedback_t: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def clocks(self) -> dict[str, float | None]:
        headers = self.headers_t if self.headers_t is not None else self.request_t
        return {
            "observation": _ms(self.frame_t, self.request_t),
            "transport": _ms(self.request_t, self.headers_t),
            "inference": _ms(headers, self.line_start_t),
            "line": _ms(self.line_start_t, self.line_done_t),
            "dispatch": _ms(self.line_done_t, self.dispatched_t),
            "app_response": _ms(self.dispatched_t, self.app_response_t),
            "feedback": _ms(self.app_response_t, self.feedback_t),
            "total": _ms(self.frame_t, self.dispatched_t),
        }

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["clocks"] = self.clocks()
        return out


class TelemetryLog:
    """Append-only JSONL logger for 6-clock action timings and model calls."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.clock = SessionClock()
        self.path = Path(path) if path else None
        self.entries: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, **fields: Any) -> dict[str, Any]:
        row = {"t": round(self.clock.now(), 4), "kind": kind, **fields}
        self.entries.append(row)
        if self.path:
            with self.path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def record_action(self, timing: ActionTiming) -> dict[str, Any]:
        return self.record("action_clock", **timing.to_dict())

    def summary(self) -> dict[str, Any]:
        totals = [
            e["clocks"]["total"]
            for e in self.entries
            if e.get("kind") == "action_clock" and isinstance((e.get("clocks") or {}).get("total"), (int, float))
        ]
        by_clock: dict[str, list[float]] = {k: [] for k in CLOCKS}
        for e in self.entries:
            if e.get("kind") != "action_clock":
                continue
            clocks = e.get("clocks") or {}
            for k in CLOCKS:
                v = clocks.get(k)
                if isinstance(v, (int, float)):
                    by_clock[k].append(float(v))

        def _stats(vals: list[float]) -> dict[str, float] | None:
            if not vals:
                return None
            s = sorted(vals)
            return {
                "n": len(s),
                "p50_ms": round(s[len(s) // 2], 1),
                "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 1),
                "mean_ms": round(sum(s) / len(s), 1),
            }

        return {
            "elapsed_s": round(self.clock.now(), 2),
            "actions": len(totals),
            "total": _stats(totals),
            "clocks": {k: _stats(v) for k, v in by_clock.items() if v},
        }
