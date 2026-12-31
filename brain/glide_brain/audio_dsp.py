"""Real-time audio stream reader, note onset/pitch DSP, and speech timeline.

Reads either:
- An append-only desktop audio feed (`/run/audio/events.jsonl` from PulseAudio +
  SileroVAD + SenseVoice-Small in Skydive-Arena / headless Linux containers), OR
- Direct 16 kHz PCM16 chunks fed in-process (macOS / live mic / virtual speaker).

Provides:
- Causal musical note onset + MIDI pitch + transposition-invariant interval tracker
  (for live melody matching & rhythm accompaniment).
- Live BPM / inter-onset tempo estimator.
- Timestamped speech event buffer aligned to the same monotonic clock as
  `FrameRingBuffer` (so deictic cues like "that one!" map to the exact frame).
"""

from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional on minimal macOS bundles
    np = None  # type: ignore[assignment]

DEFAULT_FEED = Path("/run/audio/events.jsonl")
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def pcm16_spectrum(pcm: bytes, rate: int = 16_000) -> dict[str, Any] | None:
    """Compute dominant frequency (Hz) and RMS energy for a short PCM16LE window."""
    if len(pcm) < 64:
        return None
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms < 0.002:
        return None
    win = np.hanning(len(samples))
    nfft = max(4096, 1 << (len(samples) - 1).bit_length())
    spec = np.abs(np.fft.rfft(samples * win, nfft))
    if spec.size < 3:
        return None
    idx = int(spec[1:].argmax()) + 1
    # Parabolic peak interpolation for sharper pitch estimation.
    if 1 <= idx < spec.size - 1:
        a, b, c = spec[idx - 1], spec[idx], spec[idx + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    hz = round(float(idx + delta) * rate / nfft, 1)
    return {"kind": "sound", "hz": hz, "rms": round(rms, 4)}


class NoteDetector:
    """Causal note onset + MIDI pitch + interval + BPM estimator (staccato & legato)."""

    def __init__(self) -> None:
        self.last: tuple[float, float, float] | None = None  # (t, rms, pitch)
        self.candidate: tuple[float, float, float] | None = None
        self.onset = -math.inf
        self.onset_rms = 0.0
        self.peak = 0.0
        self.recent_notes: collections.deque[dict[str, Any]] = collections.deque(maxlen=64)

    def read(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        notes: list[dict[str, Any]] = []
        for event in events:
            if event.get("kind") != "sound":
                continue
            t, hz, rms = event.get("t"), event.get("hz"), event.get("rms")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (t, hz, rms)):
                continue
            t, hz, rms = float(t), float(hz), float(rms)
            if self.last and t <= self.last[0]:
                continue
            if not (28.0 <= hz <= 4500.0 and 0.0 < rms <= 1.0):
                self.candidate = None
                continue
            pitch = 69.0 + 12.0 * math.log2(hz / 440.0)
            dt = (t - self.last[0]) if self.last is not None else 1.0
            gap = self.last is None or dt > 0.08
            if dt > 0.60:
                self.peak = 0.0
            elif gap:
                self.peak *= 0.75
            self.peak = max(rms, self.peak * 0.965)
            if self.candidate and not gap:
                start, p, level = self.candidate
                if abs(pitch - p) < 0.65 and max(level, rms) >= max(0.008, self.peak * 0.25):
                    self.onset = start
                    self.onset_rms = max(level, rms)
                    midi = round((pitch * rms + p * level) / (rms + level))
                    prev_midi = self.recent_notes[-1]["midi"] if self.recent_notes else None
                    interval = None if prev_midi is None else midi - prev_midi
                    note = {
                        "t": round(start, 4),
                        "midi": midi,
                        "note": midi_to_name(midi),
                        "hz": round(hz, 1),
                        "rms": round(max(level, rms), 4),
                        "interval": interval,
                    }
                    notes.append(note)
                    self.recent_notes.append(note)
                    self.candidate = None
                    self.last = (t, rms, pitch)
                    continue
            self.candidate = None
            pitch_jump = self.last is not None and abs(pitch - self.last[2]) >= 0.75 and rms >= max(0.012, self.peak * 0.25)
            # Require amplitude re-attacks to clear 40% of recent peak so quiet release ripples
            # cannot emit phantom decay notes or mask the real next note under the 90 ms refractory gate.
            amp_attack = self.last is not None and rms >= self.last[1] * 1.45 and rms >= max(0.012, self.peak * 0.40)
            strong_override = (
                pitch_jump
                and rms >= max(0.04, self.peak * 0.55)
                and self.onset_rms > 0.0
                and rms >= self.onset_rms * 1.8
            )
            if (t - self.onset >= 0.09 or strong_override) and ((gap and rms >= max(0.012, self.peak * 0.40)) or amp_attack or pitch_jump):
                self.candidate = (t, pitch, rms)
            self.last = (t, rms, pitch)
        return notes

    def bpm(self, window: int = 8) -> float | None:
        """Estimate live tempo (BPM) from median inter-onset interval."""
        if len(self.recent_notes) < 3:
            return None
        ts = [n["t"] for n in list(self.recent_notes)[-window:]]
        iois = [b - a for a, b in zip(ts, ts[1:]) if 0.15 <= (b - a) <= 1.5]
        if len(iois) < 2:
            return None
        iois.sort()
        med = iois[len(iois) // 2]
        return round(60.0 / med, 1) if med > 0 else None

    def intervals(self, last_n: int = 12) -> list[int]:
        """Transposition-invariant semitone interval contour of recent notes."""
        notes = list(self.recent_notes)[-last_n:]
        return [b["midi"] - a["midi"] for a, b in zip(notes, notes[1:])]


class AudioFeedReader:
    """Non-blocking reader for append-only JSONL desktop audio events."""

    def __init__(self, path: Path | str | None = None, *, live: bool = False, lookback_s: float = 0.0) -> None:
        self.path = Path(path) if path else DEFAULT_FEED
        self.enabled = self.path.is_file()
        self.live = live
        self.offset = 0
        self._checked = -1
        self._pending: list[dict[str, Any]] = []
        self.detector = NoteDetector()
        self.speech_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)
        self.history_events: list[dict[str, Any]] = []
        if live and self.enabled:
            with self.path.open("rb") as stream:
                size = stream.seek(0, 2)
                window = 262144 if lookback_s > 0 else 65536
                start = max(0, size - window)
                stream.seek(start)
                data = stream.read()
                pos = data.rfind(b"\n")
                self.offset = start + pos + 1 if pos >= 0 else start
                if lookback_s > 0 and data:
                    lines = data.splitlines()
                    if start > 0 and lines:
                        lines = lines[1:]
                    parsed = []
                    for raw_line in lines:
                        try:
                            ev = json.loads(raw_line)
                        except ValueError:
                            continue
                        if isinstance(ev, dict) and ev.get("kind") in ("sound", "speech"):
                            parsed.append(ev)
                    if parsed:
                        last_t = next((float(e["t"]) for e in reversed(parsed) if isinstance(e.get("t"), (int, float))), None)
                        if last_t is not None:
                            cutoff = last_t - float(lookback_s)
                            parsed = [e for e in parsed if not isinstance(e.get("t"), (int, float)) or float(e["t"]) >= cutoff]
                        self.history_events = parsed
                        self.detector.read(parsed)
                        for ev in parsed:
                            if ev.get("kind") == "speech" and (ev.get("text") or "").strip():
                                self._record_speech(ev)

    def refresh_enabled(self) -> bool:
        if not self.enabled and self.path.is_file():
            self.enabled = True
        return self.enabled

    def sync(self) -> list[dict[str, Any]]:
        """Non-destructively pull new events into `detector`, `speech_log`, and `_pending`."""
        if not self.refresh_enabled():
            return []
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size == self._checked:
            return []
        self._checked = size
        fresh = self._pull()
        if fresh:
            self.detector.read(fresh)
            for ev in fresh:
                if ev.get("kind") == "speech" and (ev.get("text") or "").strip():
                    self._record_speech(ev)
            self._pending.extend(fresh)
        return fresh

    def ready(self) -> bool:
        if not self.refresh_enabled():
            return False
        self.sync()
        return bool(self._pending)

    def read(self) -> list[dict[str, Any]]:
        if not self.refresh_enabled():
            return []
        self.sync()
        events, self._pending = self._pending, []
        if self.live and len(events) > 64:
            finals = [i for i, e in enumerate(events) if e.get("kind") == "speech" and e.get("final")]
            keep = set(finals[-64:])
            for i in reversed(range(len(events))):
                if len(keep) == 64:
                    break
                keep.add(i)
            return [events[i] for i in sorted(keep)]
        return events[-64:]

    def clear(self) -> None:
        """Advance past existing feed content and wipe all in-memory speech/note buffers."""
        if self.refresh_enabled():
            try:
                with self.path.open("rb") as stream:
                    stream.seek(0, 2)
                    size = stream.tell()
                    self.offset = size
                    self._checked = size
            except OSError:
                pass
        self._pending.clear()
        self.speech_log.clear()
        self.history_events.clear()
        self.detector = NoteDetector()

    def _record_speech(self, ev: dict[str, Any]) -> None:
        onset = ev.get("t")
        # Replace interim partial with final transcript sharing the same onset timestamp.
        if self.speech_log and onset is not None and self.speech_log[-1].get("t") == onset:
            self.speech_log[-1] = ev
        else:
            self.speech_log.append(ev)

    def recent_speech(self, limit: int = 12) -> list[dict[str, Any]]:
        return list(self.speech_log)[-limit:]

    def summary(self) -> str:
        """Compact live audio summary for the vision planner."""
        parts = []
        speech = self.recent_speech(8)
        if speech:
            lines = []
            for s in speech:
                tag = "FINAL" if s.get("final") else "partial"
                t = s.get("t")
                ts = f"{t:.2f}s" if isinstance(t, (int, float)) else "-"
                lines.append(f"  [{ts} {tag}] {s.get('text', '')}")
            parts.append("Recent spoken audio:\n" + "\n".join(lines))
        notes = list(self.detector.recent_notes)[-12:]
        if notes:
            seq = " ".join(f"{n['note']}(m={n['midi']},rms={n.get('rms', 0):.3f})@{n['t']:.2f}s" for n in notes)
            bpm = self.detector.bpm()
            bpm_s = f" (est. {bpm:.0f} BPM)" if bpm else ""
            parts.append(f"Recent musical notes{bpm_s}: {seq}")
        return "\n".join(parts)

    def _pull(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        try:
            with self.path.open("rb") as stream:
                stream.seek(0, 2)
                size = stream.tell()
                self._checked = size
                start = max(self.offset, size - 65536)
                stream.seek(start)
                if start != self.offset:
                    stream.readline()
                while True:
                    self.offset = stream.tell()
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict) and event.get("kind") in ("sound", "speech"):
                        events.append(event)
        except OSError:
            pass
        return events


def now_monotonic() -> float:
    return time.monotonic()
