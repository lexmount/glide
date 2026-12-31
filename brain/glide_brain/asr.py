"""Streaming speech recognition with Doubao SeedASR 2.0 (bigmodel_async,
binary frames over WebSocket). Partial text arrives while speaking; on pause the
non-streaming pass finalizes the utterance. Dynamic runtime hotwords and screen
context are passed in the opening request."""

from __future__ import annotations

import asyncio
import gzip
import json
import struct
import uuid
from collections.abc import Callable

import websockets

from . import config
from .text_utils import bare_alnum
from .text_utils import is_auth_or_quota_error

REFUSED = "Speech recognition request was refused (quota exceeded, rate limit, or invalid key). Typing still works."


def refused(error: str | None) -> bool:
    """True when the ASR service actively rejected requests (HTTP 4xx or quota)."""
    return is_auth_or_quota_error(error)


_FULL_REQUEST, _AUDIO, _RESPONSE, _ERROR = 0b0001, 0b0010, 0b1001, 0b1111
_LAST = 0b0010
_JSON, _RAW, _GZIP = 0b0001, 0b0000, 0b0001


def _frame(kind: int, payload: bytes, flags: int = 0, ser: int = _JSON) -> bytes:
    body = gzip.compress(payload)
    return bytes([0x11, (kind << 4) | flags, (ser << 4) | _GZIP, 0]) + struct.pack(">I", len(body)) + body


def _parse(b: bytes) -> dict:
    kind, flags, comp = b[1] >> 4, b[1] & 0x0F, b[2] & 0x0F
    p = b[(b[0] & 0x0F) * 4 :]
    if flags & 0b0001:
        p = p[4:]
    if kind == _ERROR:
        code, n = struct.unpack(">II", p[:8])
        return {"error": f"{code} {p[8:8 + n].decode(errors='replace')[:160]}"}
    n = struct.unpack(">I", p[:4])[0]
    body = p[4 : 4 + n]
    if comp == _GZIP and body:
        body = gzip.decompress(body)
    out = json.loads(body) if body else {}
    out["_last"] = bool(flags & _LAST)
    return out


def _words(text: str) -> list[str]:
    return [w for w in "".join(ch if ch.isalnum() else " " for ch in text.lower()).split() if w]


def _is_word_sublist(needle: list[str], haystack: list[str]) -> bool:
    """True when non-empty `needle` appears as a contiguous word slice inside `haystack`."""
    n, m = len(needle), len(haystack)
    if not n or n > m:
        return False
    for i in range(m - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def _is_word_prefix_sublist(needle: list[str], haystack: list[str]) -> bool:
    """True when `needle` aligns with a contiguous word slice of `haystack` (allowing a partial trailing word)."""
    n, m = len(needle), len(haystack)
    if not n or n > m:
        return False
    last = needle[-1]
    prefix_ok = len(last) >= 2 or n >= 2
    for i in range(m - n + 1):
        if haystack[i : i + n - 1] == needle[:-1]:
            cand = haystack[i + n - 1]
            if cand == last or (prefix_ok and cand.startswith(last)):
                return True
    return False


def _norm_bounds(st: Any, et: Any) -> tuple[int | None, int | None]:
    """Normalize raw ASR start/end timestamps, discarding zero, negative, or non-increasing ends."""
    st_i = int(st) if st is not None else None
    et_i = int(et) if et is not None else None
    if et_i is not None and (et_i <= 0 or (st_i is not None and et_i <= st_i)):
        et_i = None
    return st_i, et_i


def _stem_eq(x: str, y: str) -> bool:
    if x == y:
        return True
    return len(x) >= 2 and len(y) >= 2 and (x.startswith(y) or y.startswith(x))


def _is_stem_subseq(needle: list[str], haystack: list[str]) -> bool:
    """True when `needle` aligns with an ordered word subsequence of `haystack` allowing >=2-char stem prefixes."""
    if not needle or len(needle) > len(haystack):
        return False
    idx = 0
    for fw in haystack:
        if _stem_eq(needle[idx], fw):
            idx += 1
            if idx == len(needle):
                return True
    return False


def _is_later_peer_text(pre_part: str, later_peers: tuple[str, ...], text: str) -> bool:
    """True when `text` retains material from a distinct later peer (dropped, reordered, or fused words)."""
    if not later_peers:
        return False
    tw = _words(text)
    if not tw:
        return False
    pre_w = _words(pre_part)
    tw_joined = "".join(tw)
    for lp in later_peers:
        lw = _words(lp)
        if not lw:
            continue
        if _is_stem_subseq(lw, tw):
            return True
        distinct_lw = [w for w in lw if not any(_stem_eq(w, pw) for pw in pre_w)]
        if distinct_lw and any(_stem_eq(dw, w) for dw in distinct_lw for w in tw):
            return True
        lw_joined = "".join(lw)
        if len(lw_joined) >= 4 and (lw_joined in tw_joined or any(lw_joined in w or (len(w) >= 4 and w in lw_joined and not any(_stem_eq(w, pw) for pw in pre_w)) for w in tw)):
            return True
    return False


def _covered_done_keys(done_keys: dict, st: int | None, et: int | None, text: str) -> list[tuple]:
    """Return chronologically sorted finalized keys spanned by a multi-slot merged utterance."""
    if st is None:
        return []
    if et is not None and et > st:
        covered = [
            pk
            for pk in done_keys
            if isinstance(pk, tuple)
            and len(pk) == 2
            and isinstance(pk[0], int)
            and isinstance(pk[1], int)
            and pk[1] > pk[0]
            and (
                (st <= pk[0] and pk[1] <= et)
                or (min(et, pk[1]) - max(st, pk[0]) >= max(1, (pk[1] - pk[0]) // 2))
            )
        ]
        if len(covered) >= 2:
            covered.sort(key=lambda pk: (pk[0], pk[1]))
            return covered
        return []
    tw = _words(text)
    if et is None and tw:
        same_st_pk = None
        for pk in done_keys:
            if isinstance(pk, tuple) and len(pk) == 2 and pk[0] == st and isinstance(pk[1], int) and pk[1] > st:
                same_st_pk = pk
                break
        if same_st_pk is not None and tw != _words(done_keys.get(same_st_pk, "")):
            later_covered = [
                pk
                for pk, dv in done_keys.items()
                if isinstance(pk, tuple)
                and len(pk) == 2
                and isinstance(pk[0], int)
                and isinstance(pk[1], int)
                and pk[0] >= same_st_pk[1]
                and _words(dv)
                and _is_word_sublist(_words(dv), tw)
            ]
            if later_covered:
                later_covered.sort(key=lambda pk: (pk[0], pk[1]))
                return [same_st_pk] + later_covered
    return []


def _match_done_key(
    done_keys: dict,
    st: int | None,
    et: int | None,
    txt: str,
    *,
    allow_untimed_echo: bool = False,
    allow_silent_shift: bool = False,
    done_seqs: dict | None = None,
    cur_seq: int | set[int] | None = None,
    is_definite: bool = True,
) -> tuple | None:
    """Locate an already-finalized slot (exact, same-start, interval-overlap, same-capture-seq, or silent revision)."""
    tw = _words(txt)
    cur_seq_set: set[int] = (
        set(cur_seq) if isinstance(cur_seq, (set, frozenset, list, tuple)) else ({cur_seq} if isinstance(cur_seq, int) else set())
    )

    def _seq_overlaps(pk: tuple) -> bool:
        if not cur_seq_set or not done_seqs:
            return False
        prev = done_seqs.get(pk)
        if isinstance(prev, (set, frozenset, list, tuple)):
            return bool(set(prev) & cur_seq_set)
        return isinstance(prev, int) and prev in cur_seq_set

    if st is None and et is None:
        if (allow_untimed_echo or allow_silent_shift) and tw:
            for pk, dv in done_keys.items():
                if _words(dv) == tw:
                    return pk
        if is_definite and allow_silent_shift and tw:
            if cur_seq_set and done_seqs:
                ov_pks = [pk for pk in done_keys if _seq_overlaps(pk)]
                if ov_pks:
                    return ov_pks[-1]
            elif done_keys:
                return list(done_keys.keys())[-1]
        return None
    k = (st, et)
    if k in done_keys:
        return k
    if st is not None:
        # A merged utterance whose interval (or words when end_time is omitted) spans multiple
        # finalized chronological slots must bind to its trailing constituent slot rather than
        # attributing the combined text to the earlier prefix slot.
        covered = _covered_done_keys(done_keys, st, et, txt)
        if len(covered) >= 2:
            return covered[-1]
        for pk in done_keys:
            if isinstance(pk, tuple) and len(pk) == 2 and pk[0] == st and (pk[1] is None or (isinstance(pk[1], int) and pk[1] > st)):
                return pk
    if et is not None and tw:
        for pk, dv in done_keys.items():
            if (
                isinstance(pk, tuple)
                and len(pk) == 2
                and pk[1] == et
                and (pk[0] is None or (isinstance(pk[0], int) and pk[1] > pk[0]))
                and _words(dv) == tw
            ):
                return pk
        if is_definite:
            for pk in done_keys:
                if (
                    isinstance(pk, tuple)
                    and len(pk) == 2
                    and pk[1] == et
                    and (pk[0] is None or (isinstance(pk[0], int) and pk[1] > pk[0]))
                    and (_seq_overlaps(pk) or allow_silent_shift)
                ):
                    return pk
    # Utterance timed inside an already-finalized fully-timed interval [pk0, pk1]:
    # same-words overlaps always align with the finalized slot, and any overlapping
    # interval on the same capture sequence (or >=50% overlap at the same endpoint) aligns
    # as an in-place wording revision.
    if (st is not None or et is not None) and tw:
        best_ov_pk: tuple | None = None
        best_ov_val = -1
        for pk, dv in done_keys.items():
            if not (
                isinstance(pk, tuple)
                and len(pk) == 2
                and isinstance(pk[0], int)
                and isinstance(pk[1], int)
                and pk[1] > pk[0]
            ):
                continue
            pk0, pk1 = pk
            same_w = _words(dv) == tw
            if st is not None and et is not None and et > st:
                if st < pk1 and pk0 < et:
                    if same_w:
                        return pk
                    if is_definite:
                        ov = min(et, pk1) - max(st, pk0)
                        min_len = min(et - st, pk1 - pk0)
                        if _seq_overlaps(pk) or (ov * 2 >= min_len and et == pk1):
                            if ov > best_ov_val:
                                best_ov_val = ov
                                best_ov_pk = pk
            elif st is not None:
                if pk0 <= st < pk1 and (same_w or (is_definite and _seq_overlaps(pk))):
                    return pk
            elif et is not None:
                if pk0 < et <= pk1 and (same_w or (is_definite and _seq_overlaps(pk))):
                    return pk
        if best_ov_pk is not None:
            return best_ov_pk
    # Utterance sharing any physical capture sequence with an already-finalized utterance
    # cannot be a fresh capture unless strictly disjoint after a fully timed slot.
    if cur_seq_set and done_seqs and tw:
        for pk, dv in done_keys.items():
            if not _seq_overlaps(pk) or _words(dv) != tw:
                continue
            if (
                isinstance(pk, tuple)
                and len(pk) == 2
                and isinstance(pk[0], int)
                and isinstance(pk[1], int)
                and pk[1] > pk[0]
            ):
                if st is not None and st >= pk[1]:
                    continue
                if et is not None and et <= pk[0]:
                    continue
            return pk
        if is_definite:
            best_seq_pk: tuple | None = None
            best_seq_dist = 10**9
            for pk in done_keys:
                if not _seq_overlaps(pk):
                    continue
                if (
                    isinstance(pk, tuple)
                    and len(pk) == 2
                    and isinstance(pk[0], int)
                    and isinstance(pk[1], int)
                    and pk[1] > pk[0]
                ):
                    if st is not None and st >= pk[1]:
                        continue
                    if et is not None and et <= pk[0]:
                        continue
                    if st is None and et is not None and et > pk[1] + 250 and not allow_silent_shift:
                        continue
                    dist = abs(et - pk[1]) if et is not None else (abs(st - pk[0]) if st is not None else 0)
                else:
                    dist = 0
                if dist <= best_seq_dist:
                    best_seq_dist = dist
                    best_seq_pk = pk
            if best_seq_pk is not None:
                return best_seq_pk
    if allow_untimed_echo and tw:
        if st is None and et is not None:
            for pk, dv in done_keys.items():
                if (
                    isinstance(pk, tuple)
                    and len(pk) == 2
                    and isinstance(pk[0], int)
                    and pk[1] is None
                    and pk[0] < et
                    and _words(dv) == tw
                ):
                    return pk
        elif st is not None and et is None:
            for pk, dv in done_keys.items():
                if (
                    isinstance(pk, tuple)
                    and len(pk) == 2
                    and pk[0] is None
                    and isinstance(pk[1], int)
                    and st < pk[1]
                    and _words(dv) == tw
                ):
                    return pk
    if allow_silent_shift and tw:
        def _is_disjoint_timed(pk: tuple) -> bool:
            if not (
                isinstance(pk, tuple)
                and len(pk) == 2
                and isinstance(pk[0], int)
                and isinstance(pk[1], int)
                and pk[1] > pk[0]
            ):
                return False
            pk0, pk1 = pk
            return (st is not None and st >= pk1) or (et is not None and et <= pk0)

        for pk, dv in done_keys.items():
            if _is_disjoint_timed(pk):
                continue
            if _words(dv) == tw:
                return pk
        if is_definite:
            for pk, dv in done_keys.items():
                if _is_disjoint_timed(pk):
                    continue
                dw = _words(dv)
                if _is_word_sublist(tw, dw) or _is_word_sublist(dw, tw) or _related_replay_utterance(dv, txt):
                    return pk
    return None


def _related_replay_utterance(a: str, b: str) -> bool:
    """True when `a` and `b` share a word or prefix stem (inserted, dropped, reordered, or clipped replay words)."""
    if _same_utterance_text(a, b):
        return True
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False

    def _stem_eq(x: str, y: str) -> bool:
        if x == y:
            return True
        return len(x) >= 2 and len(y) >= 2 and (x.startswith(y) or y.startswith(x))

    return any(_stem_eq(x, y) for x in wa for y in wb)


def _same_utterance_text(prev: str, cur: str) -> bool:
    """True only when `cur` revises/completes `prev` on word boundaries or completes its final truncated word."""
    wa, wb = _words(prev), _words(cur)
    if not wa or not wb:
        return False
    if wa == wb:
        return True
    if len(wb) > len(wa) and wb[: len(wa)] == wa:
        return True
    if len(wa) > len(wb) and wa[: len(wb)] == wb:
        return True
    if len(wa) == len(wb) and wa[:-1] == wb[:-1]:
        la, lb = wa[-1], wb[-1]
        if len(la) >= 2 and lb.startswith(la):
            return True
        if len(lb) >= 2 and la.startswith(lb):
            return True
    return False


def _strip_utterance_prefix(full_text: str, prefix_text: str) -> str | None:
    """Case/punctuation-insensitive word-boundary prefix strip; returns trailing suffix or None."""
    pref_words = _words(prefix_text)
    if not pref_words:
        return None
    i, n = 0, len(full_text)
    matched = 0
    while i < n and matched < len(pref_words):
        while i < n and not full_text[i].isalnum():
            i += 1
        start = i
        while i < n and full_text[i].isalnum():
            i += 1
        if start == i:
            break
        if full_text[start:i].lower() != pref_words[matched]:
            return None
        matched += 1
    if matched < len(pref_words):
        return None
    while i < n and not full_text[i].isalnum():
        i += 1
    return full_text[i:].strip()


def _slice_spans(spans: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """Slice piecewise-constant `(byte_offset, capture_seq)` spans to `[start, end)` shifted to 0-based offsets."""
    if not spans or end <= start:
        return []
    out: list[tuple[int, int]] = []
    carry: int | None = None
    for off, sq in spans:
        if off <= start:
            carry = sq
        elif off < end:
            if not out and carry is not None:
                out.append((0, carry))
            if not out or out[-1][1] != sq:
                out.append((off - start, sq))
    if not out and carry is not None:
        out.append((0, carry))
    return out


class Stream:
    def __init__(self, cfg: dict, corpus: dict | None, on_partial: Callable[[str], None], on_final: Callable[[str], None]):
        self.cfg = cfg["asr"]
        self.corpus = corpus
        self.on_partial = on_partial
        self.on_final = on_final
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.task: asyncio.Task | None = None
        self.error: str | None = None
        self.partial = ""
        self._partial_start_ms: int | None = None
        self._partial_end_ms = 0
        self._max_verbal_partial_end_ms = 0
        self._first_verbal_seq: int | None = None
        self._first_verbal_partial = ""
        self._first_verbal_start_ms: int | None = None
        self._first_verbal_end_ms = 0
        self._seen_verbal_partials: list[dict] = []
        self._last_final_was_earlier_rev = False
        self._last_final_is_slot_rev = False
        self._last_final_slot_key: tuple | None = None
        self._last_final_covered_slots: tuple[tuple, ...] = ()
        self._last_live_batch: tuple = ()
        self._in_multi_live_batch = False
        self._in_multi_live_batch_with_first = False
        self._live_batch_seq = 0
        self._cur_live_batch_id = 0
        self._last_final_start_ms: int | None = None
        self._last_final_end_ms: int | None = None
        self.replay_ms = 0
        self.pre_drop_ms = 0
        self.has_pre_drop_bound = False
        self._pre_drop_exact_end = False
        self._pre_drop_coarse_ms = 0
        self._replay_matched_end_ms = 0
        self._lost_cutoff_seq = 0
        self._lost_cutoff_ms = 0
        self.pre_drop_seq: int | None = None
        self.pre_drop_partial = ""
        self.pre_drop_later_peers: tuple[str, ...] = ()
        self._seq_spans: list[tuple[int, int]] = []
        self._keepalive_spans: list[tuple[int, int]] = []
        self._event_marks: list[tuple[int, int]] = []
        self._fed_bytes = 0
        self._done_keys: dict = {}
        self._done_slots: dict = {}
        self._done_seqs: dict = {}
        self._done_order: list = []
        self._untimed_seq = 0
        self.ended_ms = 0
        self._finalized_audio_ms = 0
        self.flush_partial_on_last = False
        self.replay_sent = False
        self.on_replay_sent: Callable[[], None] = lambda: None

    def record_seq(self, nbytes: int, seq: int) -> None:
        if seq >= 0 and (not self._seq_spans or self._seq_spans[-1][1] != seq):
            if seq > 0 or self._seq_spans:
                self._seq_spans.append((self._fed_bytes, seq))
        self._fed_bytes += nbytes

    def mark_event(self, seq: int) -> None:
        if seq > 0:
            self._event_marks.append((self._fed_bytes, seq))

    def wire_ms_to_captured_bytes(self, ms: int) -> int:
        wire = max(0, int(ms) * 32)
        ka = 0
        for off, n in self._keepalive_spans:
            if off >= wire:
                break
            ka += min(n, wire - off)
        return max(0, wire - ka)

    def seq_at_ms(self, st_ms: int | None, et_ms: int | None, *, ignore_marks: bool = False) -> int | None:
        marks = () if ignore_marks else getattr(self, "_event_marks", ())
        if not self._seq_spans and not marks:
            return None

        def _nz_before(byte_pos: int) -> int | None:
            chosen: int | None = None
            for off, sq in self._seq_spans:
                if off > byte_pos:
                    break
                if sq > 0:
                    chosen = sq
            return chosen

        end_total = max(getattr(self, "_fed_bytes", 0), (self._seq_spans[-1][0] + 1) if self._seq_spans else 0)
        fed_b = getattr(self, "_fed_bytes", 0)
        if st_ms is not None and st_ms >= 0:
            lo = st_ms * 32
            hi = et_ms * 32 if (et_ms is not None and et_ms > st_ms) else (lo + 1)
            overlaps: list[int] = []
            for i, (off, sq) in enumerate(self._seq_spans):
                seg_end = self._seq_spans[i + 1][0] if i + 1 < len(self._seq_spans) else max(end_total, hi)
                if seg_end <= lo:
                    continue
                if off >= hi:
                    break
                if sq > 0:
                    overlaps.append(sq)
            if overlaps:
                # When an earlier pre-drop utterance was already declared lost on this stream,
                # a fresh utterance starting at or past `_lost_cutoff_ms` whose onset straddled
                # the old capture sequence MUST map to its post-loss sequence (not the lost one!).
                lost_seq = int(getattr(self, "_lost_cutoff_seq", 0) or 0)
                lost_ms = int(getattr(self, "_lost_cutoff_ms", 0) or 0)
                if not ignore_marks and lost_seq > 0 and (
                    st_ms >= lost_ms
                    or (not getattr(self, "_pre_drop_exact_end", True) and et_ms is not None and et_ms > lost_ms)
                ):
                    post_loss = [sq for sq in overlaps if sq > lost_seq]
                    if post_loss:
                        return post_loss[-1]
                    if marks:
                        eff_hi = min(hi, fed_b) if fed_b > 0 else hi
                        next_marks = [m_sq for m_off, m_sq in marks if m_off >= eff_hi]
                        if next_marks:
                            return max(0, min(next_marks) - 1)
                    return None
                return overlaps[0]
            # No non-zero speech span overlapped [lo, hi).
            # Enforce any external event mark at or after `hi` (clamped to fed bytes when no audio
            # arrived after the mark) as a strict upper bound so a delayed quiet utterance captured
            # before a later PTT/STOP can never overtake it.
            if marks:
                eff_hi = min(hi, fed_b) if fed_b > 0 else hi
                next_marks = [m_sq for m_off, m_sq in marks if m_off >= eff_hi]
                if next_marks:
                    return max(0, min(next_marks) - 1)
                for m_off, _ in marks:
                    if m_off <= lo:
                        return None
            # Otherwise if a non-zero speech span exists right after `lo` (quiet onset with start-only),
            # or fall back to the preceding non-zero speech span.
            if et_ms is None:
                for off, sq in self._seq_spans:
                    if off >= lo and sq > 0:
                        return sq
            prev = _nz_before(lo)
            if prev is not None:
                return prev
            for _, sq in self._seq_spans:
                if sq > 0:
                    return sq
            return None
        if et_ms is not None and et_ms > 0:
            target = max(0, et_ms * 32 - 1)
            if marks:
                eff_target = min(target, fed_b - 1) if fed_b > 0 else target
                next_marks = [m_sq for m_off, m_sq in marks if m_off > eff_target]
                for m_off, _ in reversed(marks):
                    if m_off <= eff_target:
                        post_nz = [sq for off, sq in self._seq_spans if m_off <= off <= target and sq > 0]
                        if post_nz:
                            return post_nz[-1]
                        if next_marks:
                            return max(0, min(next_marks) - 1)
                        return None
                if next_marks:
                    found = _nz_before(target)
                    if found is not None:
                        return min(found, max(0, min(next_marks) - 1))
                    return max(0, min(next_marks) - 1)
            found = _nz_before(target)
            if found is not None:
                return found
            for _, sq in self._seq_spans:
                if sq > 0:
                    return sq
            return None
        for _, sq in reversed(self._seq_spans):
            if sq > 0:
                return sq
        return None

    def seqs_in_ms(self, st_ms: int | None, et_ms: int | None) -> set[int]:
        """Return every nonzero capture sequence overlapped by `[st_ms, et_ms)` (or the single sequence at an endpoint)."""
        if not self._seq_spans:
            return set()
        if st_ms is not None and st_ms >= 0 and et_ms is not None and et_ms > st_ms:
            lo, hi = st_ms * 32, et_ms * 32
            end_total = max(getattr(self, "_fed_bytes", 0), self._seq_spans[-1][0] + 1)
            out: set[int] = set()
            for i, (off, sq) in enumerate(self._seq_spans):
                seg_end = self._seq_spans[i + 1][0] if i + 1 < len(self._seq_spans) else max(end_total, hi)
                if seg_end <= lo:
                    continue
                if off >= hi:
                    break
                if sq > 0:
                    out.add(sq)
            if out:
                return out
        sq = self.seq_at_ms(st_ms, et_ms, ignore_marks=True)
        return {sq} if sq is not None else set()

    def _has_speech_after_ms(self, ms: int) -> bool:
        """True when a nonzero capture sequence starts at or after `ms` (beyond finalized audio)."""
        if not self._seq_spans or ms <= 0:
            return False
        cutoff_b = int(ms) * 32
        return any(sq > 0 and off >= cutoff_b for off, sq in self._seq_spans)

    def _voiced_end_after_ms(self, ms: int) -> int:
        """Latest end (ms) of any nonzero capture span extending past `ms`, or 0 when silent after `ms`."""
        if not self._seq_spans or ms < 0:
            return 0
        bound_b = int(ms) * 32
        end_total = max(int(getattr(self, "_fed_bytes", 0) or 0), int(getattr(self, "replay_ms", 0) or 0) * 32)
        best = 0
        for i, (off, sq) in enumerate(self._seq_spans):
            seg_end = self._seq_spans[i + 1][0] if i + 1 < len(self._seq_spans) else end_total
            if sq > 0 and seg_end > bound_b:
                best = max(best, seg_end // 32)
        return best

    def _is_silent_since(self, ms: int) -> bool:
        """True when audio sequences are tracked and zero new voiced speech arrived at or after `ms`."""
        return bool(self._seq_spans and ms > 0 and not self._has_speech_after_ms(ms))

    def _span_end_ms_for_start(self, st_ms: int | None) -> int:
        """End timestamp (ms) of the capture span containing `st_ms` without leaping across later speech."""
        if st_ms is not None and self._seq_spans:
            target_b = max(0, int(st_ms)) * 32
            for i, (off, sq) in enumerate(self._seq_spans):
                nxt = self._seq_spans[i + 1][0] if i + 1 < len(self._seq_spans) else self._fed_bytes
                if off <= target_b < nxt:
                    if sq > 0:
                        return max(int(st_ms), nxt // 32)
                    # If jitter placed `st_ms` inside leading silence, stop at the next voiced span's end.
                    for j in range(i + 1, len(self._seq_spans)):
                        if self._seq_spans[j][1] > 0:
                            nxt_j = self._seq_spans[j + 1][0] if j + 1 < len(self._seq_spans) else self._fed_bytes
                            return max(int(st_ms), nxt_j // 32)
                    break
        return self._fed_bytes // 32 if self._fed_bytes > 0 else 0

    def _has_post_drop_speech_burst(self) -> bool:
        """True when post-drop speech (`seq > pre_drop_seq`) entered after a silence gap or spans >= 300ms."""
        if not self.has_pre_drop_bound or not self._seq_spans:
            return False
        pre_sq = self.pre_drop_seq or 0
        bound_b = self.pre_drop_ms * 32
        end_total = max(getattr(self, "_fed_bytes", 0), self._seq_spans[-1][0] + 1)
        saw_zero = False
        post_speech_bytes = 0
        for i, (off, sq) in enumerate(self._seq_spans):
            seg_end = self._seq_spans[i + 1][0] if i + 1 < len(self._seq_spans) else end_total
            if seg_end <= bound_b:
                continue
            ov = seg_end - max(off, bound_b)
            if sq == 0:
                saw_zero = True
            elif sq > pre_sq:
                if saw_zero:
                    return True
                post_speech_bytes += max(0, ov)
                if post_speech_bytes >= 300 * 32:
                    return True
        return False

    def _can_inherit_partial(self, txt: str, eff_et: int | None, *, eff_st: int | None = None) -> bool:
        """True only when an untimed/end-only final can safely inherit active partial timing."""
        if not self.partial or not _same_utterance_text(self.partial, txt):
            return False
        if self._has_post_drop_speech_burst():
            return False
        if (
            self.has_pre_drop_bound
            and self.pre_drop_ms > 0
            and self._voiced_end_after_ms(self.pre_drop_ms) > self.pre_drop_ms
        ):
            if _words(txt) != _words(self.partial):
                return False
            if self.pre_drop_partial and _words(txt) != _words(self.pre_drop_partial):
                return False
            if eff_st is not None and self._partial_end_ms > 0 and eff_st >= self._partial_end_ms - 50:
                return False
        if (
            eff_et is not None
            and self._partial_start_ms is not None
            and self._partial_end_ms > 0
            and eff_et > self._partial_end_ms
            and self._seq_spans
        ):
            p_sq = self.seq_at_ms(self._partial_start_ms, self._partial_end_ms, ignore_marks=True)
            e_sq = self.seq_at_ms(None, eff_et, ignore_marks=True)
            if p_sq is not None and e_sq is not None and e_sq != p_sq:
                return False
        return True

    def start(self) -> Stream:
        self.task = asyncio.create_task(self._run())
        return self

    def feed(self, pcm: bytes) -> None:
        # Cap undrained queue (~20s) so an un-acknowledged socket never grows unboundedly.
        while self.queue.qsize() >= 200:
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.queue.put_nowait(pcm)

    def end(self) -> None:
        self.queue.put_nowait(None)

    async def wait(self, timeout: float = 8) -> None:
        if self.task:
            try:
                async with asyncio.timeout(timeout):
                    await self.task
            except TimeoutError:
                self.error = self.error or "speech recognition timed out"
                self.task.cancel()

    def _request(self) -> bytes:
        req = {
            "user": {"uid": "glide"},
            "audio": {"format": "pcm", "codec": "raw", "rate": 16000, "bits": 16, "channel": 1},
            "request": {
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": True,
                "enable_nonstream": True,
                "show_utterances": True,
                "result_type": "single",
                "end_window_size": int(self.cfg.get("end_window_ms", 800)),
            },
        }
        if self.corpus:
            req["request"]["corpus"] = self.corpus
        return json.dumps(req, ensure_ascii=False).encode()

    async def _run(self) -> None:
        headers = {
            "X-Api-App-Key": config.secret(self.cfg["app_id_key"]) or "",
            "X-Api-Access-Key": config.secret(self.cfg["token_key"]) or "",
            "X-Api-Resource-Id": self.cfg["resource"],
            "X-Api-Connect-Id": str(uuid.uuid4()),
        }
        try:
            async with websockets.connect(
                self.cfg["url"], additional_headers=headers, open_timeout=8, proxy=None, max_size=None
            ) as ws:
                await ws.send(_frame(_FULL_REQUEST, self._request()))
                ack = _parse(await asyncio.wait_for(ws.recv(), timeout=8.0))
                if "error" in ack:
                    self.error = f"asr: {ack['error']}"
                    return
                reader = asyncio.create_task(self._read(ws))
                pending: bytes | None = None
                silence_frame = b"\x00\x00" * 1600  # 100 ms keepalive prevents server 45000081 audio timeout
                while True:
                    if reader.done():
                        break
                    get_task = asyncio.create_task(self.queue.get())
                    done, _ = await asyncio.wait(
                        {get_task, reader},
                        timeout=0.08 if pending is not None else 1.5,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if reader in done:
                        if not get_task.done():
                            get_task.cancel()
                            await asyncio.gather(get_task, return_exceptions=True)
                        break
                    if get_task not in done:
                        get_task.cancel()
                        await asyncio.gather(get_task, return_exceptions=True)
                        if pending is not None:
                            await ws.send(_frame(_AUDIO, pending, 0, _RAW))
                            pending = None
                            if not self.replay_sent:
                                self.replay_sent = True
                                self.on_replay_sent()
                        else:
                            if self._seq_spans and self._seq_spans[-1][1] != 0:
                                self._seq_spans.append((self._fed_bytes, 0))
                            self._keepalive_spans.append((self._fed_bytes, len(silence_frame)))
                            self._fed_bytes += len(silence_frame)
                            await ws.send(_frame(_AUDIO, silence_frame, 0, _RAW))
                        continue
                    chunk = get_task.result()
                    if chunk is None:
                        await ws.send(_frame(_AUDIO, pending or b"\x00\x00" * 160, _LAST, _RAW))
                        if not self.replay_sent:
                            self.replay_sent = True
                            self.on_replay_sent()
                        break
                    if pending is not None:
                        await ws.send(_frame(_AUDIO, pending, 0, _RAW))
                        if not self.replay_sent:
                            self.replay_sent = True
                            self.on_replay_sent()
                    pending = chunk
                    if reader.done():
                        break
                await reader
        except Exception as exc:  # noqa: BLE001
            self.error = f"asr: {type(exc).__name__}: {exc}"[:200]

    async def _read(self, ws) -> None:
        async for raw in ws:
            self._last_final_covered_slots = ()
            r = _parse(raw)
            if "error" in r:
                self.error = f"asr: {r['error']}"
                return
            raw_res = r.get("result")
            results = raw_res if isinstance(raw_res, list) else ([raw_res] if isinstance(raw_res, dict) else [])
            latest_live = ""
            saw_utt = False
            def _emit_untimed_final(txt: str) -> None:
                self._untimed_seq += 1
                key = ("untimed", self._untimed_seq)
                self._done_keys[key] = txt
                self._done_order.append(key)
                self.partial = ""
                self._last_final_covered_slots = ()
                self.on_final(txt)

            def _replace_with_final_top(txt: str) -> None:
                self._untimed_seq += 1
                key = ("final_top", self._untimed_seq)
                self._done_keys = {key: txt}
                self._done_order = [key]
                self.partial = ""
                self.on_final(txt)

            def _joined_done() -> str:
                return " ".join(
                    self._done_keys[k].strip()
                    for k in self._done_order
                    if self._done_keys.get(k)
                ).strip()

            is_last = bool(r.get("_last"))
            frame_top = ""
            if is_last:
                # Only treat a terminal frame as single-`frame_top` when the final result
                # provides `text` (never let an earlier result[0]'s stale text hijack a later
                # result[1] whose own `text` is absent/blank).
                if len(results) == 1 and isinstance(results[0], dict):
                    frame_top = (results[0].get("text") or "").strip()
                elif len(results) > 1 and isinstance(results[-1], dict):
                    frame_top = (results[-1].get("text") or "").strip()
            if is_last and frame_top:
                # Resolve the entire terminal frame atomically before firing any callback so a
                # result-list split or shortened segment can NEVER execute an unqualified prefix
                # ahead of its prohibition or corrupt `Utterance.finish()`.
                pre_frame_done = _joined_done()
                pre_keys = dict(self._done_keys)
                pre_seqs = dict(self._done_seqs)
                pre_sil_ms = max(self.ended_ms, self._finalized_audio_ms)
                tail_from_done = _strip_utterance_prefix(frame_top, pre_frame_done) if pre_frame_done else None
                new_starts: list[int] = []
                new_ends: list[int] = []
                all_starts: list[int] = []
                all_ends: list[int] = []
                nv_starts: list[int] = []
                nv_ends: list[int] = []
                saw_new_verbal = False
                rev_slot_key: tuple | None = None
                rev_covered_slots: list[tuple] = []
                new_slot_keys: list[tuple] = []
                all_utt_txts: list[str] = []
                parsed_utt_bounds: list[tuple[tuple | None, int | None, int | None, bool]] = []
                changed_utts: list[tuple[str, int | None, int | None, bool, tuple, bool]] = []
                rev_map: dict[tuple, str] = {}
                has_rev_utt = False
                has_verbal_rev_utt = False
                for res in results:
                    if isinstance(res, dict):
                        for u in res.get("utterances") or []:
                            st, et = _norm_bounds(u.get("start_time"), u.get("end_time"))
                            txt = (u.get("text") or "").strip()
                            if txt:
                                all_utt_txts.append(txt)
                            has_w = bool(bare_alnum(txt))
                            if u.get("definite"):
                                if et is not None:
                                    self.ended_ms = max(self.ended_ms, et)
                                    self._finalized_audio_ms = max(self._finalized_audio_ms, et)
                                elif self._fed_bytes > 0:
                                    self._finalized_audio_ms = max(
                                        self._finalized_audio_ms,
                                        self._span_end_ms_for_start(st),
                                    )
                            k = (st, et) if (st is not None or et is not None) else None
                            if st is not None or et is not None:
                                cur_u_seq = self.seqs_in_ms(st, et)
                            else:
                                nz_cur_u = [sq for _, sq in self._seq_spans if sq > 0]
                                cur_u_seq = {nz_cur_u[-1]} if nz_cur_u else set()
                            match_k = _match_done_key(
                                pre_keys,
                                st,
                                et,
                                txt,
                                allow_untimed_echo=(not self._has_speech_after_ms(pre_sil_ms)),
                                allow_silent_shift=self._is_silent_since(pre_sil_ms),
                                done_seqs=pre_seqs,
                                cur_seq=cur_u_seq,
                            )
                            parsed_utt_bounds.append((match_k, int(st) if st is not None else None, int(et) if et is not None else None, has_w))
                            if txt and (match_k is None or pre_keys.get(match_k) != txt):
                                is_u_rev = match_k is not None
                                if is_u_rev:
                                    has_rev_utt = True
                                    rev_map[match_k] = txt
                                    if has_w or bool(bare_alnum(pre_keys.get(match_k, ""))):
                                        has_verbal_rev_utt = True
                                    default_slot = (
                                        ("st", int(match_k[0]))
                                        if (isinstance(match_k, tuple) and len(match_k) == 2 and isinstance(match_k[0], int) and isinstance(match_k[1], int) and match_k[1] > match_k[0])
                                        else match_k
                                    )
                                    u_slot = self._done_slots.get(match_k, default_slot)
                                    rev_slot_key = u_slot
                                    cov_ks = _covered_done_keys(pre_keys, st, et, txt)
                                    for ck in cov_ks:
                                        ck_slot = self._done_slots.get(ck, ("st", int(ck[0])))
                                        if ck_slot not in rev_covered_slots:
                                            rev_covered_slots.append(ck_slot)
                                elif k is not None:
                                    u_slot = ("st", int(st)) if (st is not None and et is not None and et > st) else k
                                    new_slot_keys.append(u_slot)
                                else:
                                    self._untimed_seq += 1
                                    u_slot = ("untimed", self._untimed_seq)
                                u_st = int(st) if st is not None else None
                                u_et = int(et) if et is not None else None
                                changed_utts.append((txt, u_st, u_et, is_u_rev, u_slot, bool(u.get("definite"))))
                            if has_w:
                                if st is not None:
                                    all_starts.append(int(st))
                                if et is not None:
                                    all_ends.append(int(et))
                                if match_k is None or pre_keys.get(match_k) != txt:
                                    saw_new_verbal = True
                                    if st is not None:
                                        new_starts.append(int(st))
                                    if et is not None:
                                        new_ends.append(int(et))
                            else:
                                if st is not None:
                                    nv_starts.append(int(st))
                                if et is not None:
                                    nv_ends.append(int(et))
                # If explicit new/changed verbal utterances carry words missing from a stale
                # `frame_top` (or `frame_top` stays identical to a longer `pre_frame_done` while a
                # new utterance carries a strictly shorter subset), fall through to per-utterance
                # emission instead of pairing stale `frame_top` with the new utterance's timestamps.
                changed_verbal_utts = [u for u in changed_utts if bare_alnum(u[0])]
                ft_w = _words(frame_top)
                pre_done_words = _words(pre_frame_done)
                changed_words = _words(" ".join(u[0] for u in changed_verbal_utts))
                stale_top_vs_utts = bool(
                    changed_verbal_utts
                    and not has_verbal_rev_utt
                    and (
                        any(not all(w in ft_w for w in _words(u[0])) for u in changed_verbal_utts)
                        or (
                            bool(pre_done_words)
                            and _is_word_sublist(ft_w, pre_done_words)
                            and changed_words != ft_w
                        )
                    )
                )
                if not stale_top_vs_utts:
                    # When a terminal frame revises any historical finalized slot alongside another
                    # changed utterance, a trailing suffix in frame_top (case/punctuation-insensitive),
                    # or a distinct standalone frame_top tail, emit each segment individually so
                    # neither revision identity (including dual-slot nonverbal revisions) nor post-PTT
                    # chronology can ever be lost by collapsing distinct segments into one callback.
                    joined_u = " ".join(all_utt_txts).strip()
                    extra_tail = ""
                    if joined_u:
                        stripped = _strip_utterance_prefix(frame_top, joined_u)
                        if stripped:
                            extra_tail = stripped
                        elif not bare_alnum(joined_u) and frame_top.startswith(joined_u) and len(frame_top) > len(joined_u):
                            extra_tail = frame_top[len(joined_u) :].strip()
                    ft_words = _words(frame_top)
                    rebuilt_cum = " ".join(
                        rev_map.get(k_ord, pre_keys.get(k_ord, ""))
                        for k_ord in self._done_order
                        if rev_map.get(k_ord, pre_keys.get(k_ord, ""))
                    ).strip()
                    rebuilt_words = _words(rebuilt_cum)
                    is_cum_of_rev = bool(has_rev_utt and rebuilt_words and (ft_words == rebuilt_words or _is_word_sublist(ft_words, rebuilt_words)))
                    standalone_top = bool(
                        ft_words
                        and not extra_tail
                        and not is_cum_of_rev
                        and ft_words != _words(joined_u)
                        and not any(_words(u[0]) == ft_words for u in changed_utts)
                        and not (pre_done_words and _is_word_sublist(ft_words, pre_done_words))
                    )
                    if standalone_top:
                        extra_tail = frame_top
                    distinct_rev_slots = list(dict.fromkeys(u[4] for u in changed_utts if u[3]))
                    substantive_rev_slots = list(
                        dict.fromkeys(
                            u[4]
                            for u in changed_utts
                            if u[3]
                            and any(
                                self._done_slots.get(pk, (("st", int(pk[0])) if (isinstance(pk, tuple) and len(pk) == 2 and isinstance(pk[0], int) and isinstance(pk[1], int) and pk[1] > pk[0]) else pk)) == u[4]
                                and _words(u[0]) != _words(pre_keys.get(pk, ""))
                                for pk in pre_keys
                            )
                        )
                    )
                    pre_order_slots = list(
                        dict.fromkeys(
                            self._done_slots.get(
                                pk,
                                ("st", int(pk[0]))
                                if (isinstance(pk, tuple) and len(pk) == 2 and isinstance(pk[0], int) and isinstance(pk[1], int) and pk[1] > pk[0])
                                else pk,
                            )
                            for pk in self._done_order
                            if pk in pre_keys
                        )
                    )
                    silent_terminal_rev = bool(
                        has_rev_utt
                        and not new_slot_keys
                        and self._is_silent_since(pre_sil_ms)
                    )
                    earlier_pre_slots = set(pre_order_slots[:-1]) if len(pre_order_slots) >= 2 else set()
                    has_earlier_slot_rev = bool(
                        silent_terminal_rev
                        and earlier_pre_slots
                        and any(u[3] and u[4] in earlier_pre_slots for u in changed_utts)
                    )
                    if has_earlier_slot_rev:
                        # Silent terminal revision touched an earlier finalized slot alongside a
                        # later finalized slot: NEVER bundle the cumulative top text onto the
                        # earlier slot. Emit substantively changed earlier slot text strictly on
                        # its own slot, and attribute any remaining trailing text to the trailing
                        # finalized slot (`pre_order_slots[-1]`).
                        last_pre_k = self._done_order[-1]
                        last_pre_slot = pre_order_slots[-1]
                        earlier_changed = [u for u in changed_utts if u[3] and u[4] in earlier_pre_slots]
                        trailing_changed = [u for u in changed_utts if not (u[3] and u[4] in earlier_pre_slots)]
                        rem_top = frame_top
                        for ek in self._done_order[:-1]:
                            for cand_p in (rev_map.get(ek), pre_keys.get(ek)):
                                if not cand_p:
                                    continue
                                st_rem = _strip_utterance_prefix(rem_top, cand_p)
                                if st_rem is not None:
                                    rem_top = st_rem.strip()
                                    break
                        self._untimed_seq += 1
                        top_k = ("final_top", self._untimed_seq)
                        self._done_keys = {top_k: frame_top}
                        self._done_slots = {top_k: top_k}
                        top_seq_u = self.seq_at_ms(
                            min(all_starts) if all_starts else None,
                            max(all_ends) if all_ends else None,
                            ignore_marks=True,
                        ) if (all_starts or all_ends) else None
                        self._done_seqs = {top_k: top_seq_u} if top_seq_u is not None else {}
                        self._done_order = [top_k]
                        self.partial = ""
                        self._partial_start_ms = None
                        self._partial_end_ms = 0
                        for u_txt, u_st, u_et, u_rev, u_slot, _u_def in earlier_changed:
                            self._last_final_was_earlier_rev = True
                            self._last_final_is_slot_rev = True
                            self._last_final_slot_key = u_slot
                            self._last_final_start_ms = u_st
                            self._last_final_end_ms = u_et
                            self.on_final(u_txt)
                        if rem_top and bare_alnum(rem_top):
                            rem_w = _words(rem_top)
                            tr_joined = " ".join(u[0] for u in trailing_changed).strip()
                            if trailing_changed and _words(tr_joined) == rem_w:
                                for u_txt, u_st, u_et, u_rev, u_slot, _u_def in trailing_changed:
                                    self._last_final_was_earlier_rev = True
                                    self._last_final_is_slot_rev = True
                                    self._last_final_slot_key = u_slot
                                    self._last_final_start_ms = u_st
                                    self._last_final_end_ms = u_et
                                    self.on_final(u_txt)
                            elif rem_w != _words(pre_keys.get(last_pre_k, "")) or trailing_changed:
                                last_st = (
                                    int(last_pre_k[0])
                                    if (isinstance(last_pre_k, tuple) and len(last_pre_k) == 2 and isinstance(last_pre_k[0], int))
                                    else None
                                )
                                last_et = (
                                    int(last_pre_k[1])
                                    if (isinstance(last_pre_k, tuple) and len(last_pre_k) == 2 and isinstance(last_pre_k[1], int))
                                    else None
                                )
                                self._last_final_was_earlier_rev = True
                                self._last_final_is_slot_rev = True
                                self._last_final_slot_key = last_pre_slot
                                self._last_final_start_ms = last_st
                                self._last_final_end_ms = last_et
                                self.on_final(rem_top)
                        elif trailing_changed:
                            for u_txt, u_st, u_et, u_rev, u_slot, _u_def in trailing_changed:
                                self._last_final_was_earlier_rev = True
                                self._last_final_is_slot_rev = True
                                self._last_final_slot_key = u_slot
                                self._last_final_start_ms = u_st
                                self._last_final_end_ms = u_et
                                self.on_final(u_txt)
                        return
                    silent_single_rev = bool(
                        silent_terminal_rev
                        and (len(distinct_rev_slots) <= 1 or len(substantive_rev_slots) <= 1)
                    )
                    if pre_keys and has_rev_utt and not silent_single_rev and (
                        len(changed_utts) >= 2
                        or (bool(extra_tail) and not (standalone_top and not changed_verbal_utts and self._is_silent_since(pre_sil_ms)))
                    ):
                        self._untimed_seq += 1
                        top_k = ("final_top", self._untimed_seq)
                        self._done_keys = {top_k: frame_top}
                        self._done_slots = {top_k: top_k}
                        top_seq_u = self.seq_at_ms(
                            min(all_starts) if all_starts else None,
                            max(all_ends) if all_ends else None,
                            ignore_marks=True,
                        ) if (all_starts or all_ends) else None
                        self._done_seqs = {top_k: top_seq_u} if top_seq_u is not None else {}
                        self._done_order = [top_k]
                        prior_p_txt, prior_p_st, prior_p_et = self.partial, self._partial_start_ms, self._partial_end_ms
                        self.partial = ""
                        self._partial_start_ms = None
                        self._partial_end_ms = 0
                        for u_txt, u_st, u_et, u_rev, u_slot, _u_def in changed_utts:
                            eff_st, eff_et = u_st, u_et
                            if not u_rev and eff_st is None and prior_p_txt and _same_utterance_text(prior_p_txt, u_txt) and not self._has_post_drop_speech_burst():
                                if prior_p_st is not None:
                                    eff_st = prior_p_st
                                if eff_et is None and prior_p_et > 0:
                                    eff_et = prior_p_et
                            self._last_final_was_earlier_rev = u_rev
                            self._last_final_is_slot_rev = u_rev
                            self._last_final_slot_key = u_slot
                            self._last_final_start_ms = eff_st
                            self._last_final_end_ms = eff_et
                            self.on_final(u_txt)
                        if extra_tail:
                            if silent_terminal_rev:
                                # Zero new voiced audio arrived after finalized slots: reworded top
                                # text is still a revision of the trailing revised slot, never a fresh command.
                                tail_slot = (
                                    substantive_rev_slots[-1]
                                    if substantive_rev_slots
                                    else (distinct_rev_slots[-1] if distinct_rev_slots else rev_slot_key)
                                )
                                self._last_final_was_earlier_rev = True
                                self._last_final_is_slot_rev = True
                                self._last_final_slot_key = tail_slot
                                self._last_final_start_ms = None
                                self._last_final_end_ms = None
                                self.on_final(extra_tail)
                            else:
                                t_st: int | None = None
                                t_et: int | None = None
                                if prior_p_txt and _same_utterance_text(prior_p_txt, extra_tail) and not self._has_post_drop_speech_burst():
                                    t_st = prior_p_st
                                    t_et = prior_p_et or None
                                self._last_final_was_earlier_rev = False
                                self._last_final_is_slot_rev = False
                                self._last_final_slot_key = None
                                self._last_final_start_ms = t_st
                                self._last_final_end_ms = t_et
                                self.on_final(extra_tail)
                        return
                    # When a terminal frame carries changed top-level text without a substantive
                    # revised child (childless, unchanged historical child, cosmetic-only earlier
                    # child, or punctuation-only child), strip leading finalized slots whose words
                    # prefix `frame_top` so cumulative revisions bind to the modified trailing slot.
                    cosmetic_only_rev = bool(silent_terminal_rev and not substantive_rev_slots)
                    if (
                        pre_keys
                        and (rev_slot_key is None or cosmetic_only_rev)
                        and not new_slot_keys
                        and bare_alnum(frame_top)
                        and (not tail_from_done or self._is_silent_since(pre_sil_ms))
                    ):
                        rem_text = frame_top
                        rem_order = list(self._done_order)
                        while len(rem_order) > 1:
                            first_k = rem_order[0]
                            first_v = pre_keys.get(first_k, "")
                            stripped_head = _strip_utterance_prefix(rem_text, first_v) if first_v else None
                            if stripped_head and bare_alnum(stripped_head):
                                rem_text = stripped_head
                                rem_order.pop(0)
                            else:
                                break
                        rem_keys = {k_rem: pre_keys[k_rem] for k_rem in rem_order if k_rem in pre_keys} or pre_keys
                        rem_set = set(rem_keys.keys())
                        rem_starts = [b_st for b_mk, b_st, _, b_w in parsed_utt_bounds if b_w and b_st is not None and (b_mk is None or b_mk in rem_set)]
                        rem_ends = [b_et for b_mk, _, b_et, b_w in parsed_utt_bounds if b_w and b_et is not None and (b_mk is None or b_mk in rem_set)]
                        top_st = min(rem_starts) if rem_starts else None
                        top_et = max(rem_ends) if rem_ends else None
                        if top_st is not None or top_et is not None:
                            top_seqs = self.seqs_in_ms(top_st, top_et)
                        else:
                            nz_top = [sq for _, sq in self._seq_spans if sq > 0]
                            top_seqs = {nz_top[-1]} if nz_top else set()
                        top_mk = _match_done_key(
                            rem_keys,
                            top_st,
                            top_et,
                            rem_text,
                            allow_untimed_echo=(not self._has_speech_after_ms(pre_sil_ms)),
                            allow_silent_shift=self._is_silent_since(pre_sil_ms),
                            done_seqs=pre_seqs,
                            cur_seq=top_seqs,
                        )
                        if top_mk is not None:
                            default_top_slot = (
                                ("st", int(top_mk[0]))
                                if (isinstance(top_mk, tuple) and len(top_mk) == 2 and isinstance(top_mk[0], int) and isinstance(top_mk[1], int) and top_mk[1] > top_mk[0])
                                else top_mk
                            )
                            rev_slot_key = self._done_slots.get(top_mk, default_top_slot)
                            has_rev_utt = True
                    elif silent_single_rev and substantive_rev_slots:
                        rev_slot_key = substantive_rev_slots[-1]
                    # Never borrow start/end times from already-finalized historical segments when
                    # emitting a new verbal utterance or cumulative tail. A same-slot revision that
                    # extends an earlier utterance (`has_rev_utt=True`) is a revision, not an append tail.
                    is_tail_only = bool(tail_from_done and not has_rev_utt)
                    if saw_new_verbal or is_tail_only or (bool(pre_keys) and bool(bare_alnum(frame_top))):
                        st_pool = new_starts
                        et_pool = new_ends
                    else:
                        st_pool = all_starts or (nv_starts if not bare_alnum(frame_top) else [])
                        et_pool = all_ends or (nv_ends if not bare_alnum(frame_top) else [])
                    cand_st = min(st_pool) if st_pool else None
                    cand_et = max(et_pool) if et_pool else None
                    emit_txt = (tail_from_done or "") if is_tail_only else frame_top
                    inherit_p = self._can_inherit_partial(emit_txt, cand_et, eff_st=cand_st)
                    prior_p_txt, prior_p_st, prior_p_et = self.partial, self._partial_start_ms, self._partial_end_ms
                    has_later_unresolved_partial = bool(
                        prior_p_txt
                        and bare_alnum(prior_p_txt)
                        and not inherit_p
                        and cand_et is not None
                        and (
                            (prior_p_st is not None and prior_p_st >= cand_et)
                            or (
                                prior_p_et > cand_et
                                and not _same_utterance_text(prior_p_txt, frame_top)
                                and not _is_word_sublist(_words(prior_p_txt), _words(frame_top))
                            )
                        )
                    )
                    if has_later_unresolved_partial and self.flush_partial_on_last:
                        # Terminal `frame_top` ended before a disjoint later unresolved partial:
                        # fall through to the `flush_partial_on_last` path so both the earlier
                        # final and the later unresolved partial are flushed together.
                        pass
                    else:
                        self._untimed_seq += 1
                        key = ("final_top", self._untimed_seq)
                        self._done_keys = {key: frame_top}
                        self._done_slots = {key: key}
                        self._done_order = [key]
                        if not has_later_unresolved_partial:
                            self.partial = ""
                            self._partial_start_ms = None
                            self._partial_end_ms = 0
                        self._last_final_was_earlier_rev = has_later_unresolved_partial
                        is_top_rev = bool(not is_tail_only and rev_slot_key is not None)
                        self._last_final_is_slot_rev = is_top_rev
                        self._last_final_slot_key = (
                            rev_slot_key
                            if is_top_rev
                            else (new_slot_keys[-1] if len(new_slot_keys) == 1 else None)
                        )
                        self._last_final_covered_slots = tuple(rev_covered_slots) if is_top_rev else ()
                        self._last_final_start_ms = min(st_pool) if st_pool else (prior_p_st if inherit_p else None)
                        self._last_final_end_ms = (
                            cand_et
                            if cand_et is not None
                            else (
                                prior_p_et
                                if (inherit_p and prior_p_et > 0)
                                else (None if bare_alnum(frame_top) else (self.ended_ms or None))
                            )
                        )
                        top_seq_f = (
                            self.seq_at_ms(self._last_final_start_ms, self._last_final_end_ms, ignore_marks=True)
                            if (self._last_final_start_ms is not None or self._last_final_end_ms is not None)
                            else None
                        )
                        self._done_seqs = {key: top_seq_f} if top_seq_f is not None else {}
                        if not pre_frame_done:
                            self.on_final(frame_top)
                        elif (
                            _is_word_sublist(ft_w, pre_done_words)
                            and not changed_verbal_utts
                            and not has_verbal_rev_utt
                            and (bool(all_utt_txts) or not _same_utterance_text(prior_p_txt, frame_top))
                        ):
                            pass
                        elif is_tail_only:
                            if emit_txt:
                                self.on_final(emit_txt)
                        else:
                            self.on_final(frame_top)
                        return

            new_utts_items: list[tuple[str, int | None, int | None, bool, tuple]] = []
            live_items: list[tuple[str, int | None, int]] = []
            latest_live_start: int | None = None
            latest_live_end = 0
            max_def_end = 0
            saw_non_rev_def = False
            frame_sil_ms = max(self.ended_ms, self._finalized_audio_ms)
            for result in results:
                if not isinstance(result, dict):
                    continue
                utts = result.get("utterances") or []
                top_txt = (result.get("text") or "").strip()
                if utts:
                    saw_utt = True
                    for u in utts:
                        txt = (u.get("text") or "").strip()
                        st, et = _norm_bounds(u.get("start_time"), u.get("end_time"))
                        if u.get("definite"):
                            st_ms = int(st or 0) if st is not None else None
                            et_ms = int(et or 0) if et is not None else 0
                            max_def_end = max(max_def_end, et_ms)
                            sil_ms = frame_sil_ms
                            pre_eff_st = st_ms
                            pre_eff_et: int | None = et_ms if et is not None else None
                            if not (et is not None and self._partial_end_ms > et_ms):
                                if self._can_inherit_partial(txt, pre_eff_et if pre_eff_st is None else None, eff_st=pre_eff_st):
                                    if pre_eff_st is None and self._partial_start_ms is not None:
                                        pre_eff_st = self._partial_start_ms
                                    if pre_eff_et is None and self._partial_end_ms > 0:
                                        pre_eff_et = self._partial_end_ms
                            eff_key_st = pre_eff_st if st is None else st
                            eff_key_et = pre_eff_et if et is None else et
                            if eff_key_st is None and eff_key_et is None:
                                self._untimed_seq += 1
                                key = ("untimed", self._untimed_seq)
                                slot_key: tuple = key
                            else:
                                key = (eff_key_st, eff_key_et)
                                slot_key = (
                                    ("st", int(eff_key_st))
                                    if (eff_key_st is not None and eff_key_et is not None and eff_key_et > eff_key_st)
                                    else key
                                )
                            if pre_eff_st is not None or pre_eff_et is not None:
                                cur_def_seqs = self.seqs_in_ms(pre_eff_st, pre_eff_et)
                            else:
                                nz_cur = [sq for _, sq in self._seq_spans if sq > 0]
                                cur_def_seqs = {nz_cur[-1]} if nz_cur else set()
                            match_key = _match_done_key(
                                self._done_keys,
                                eff_key_st,
                                eff_key_et,
                                txt,
                                allow_untimed_echo=(not self._has_speech_after_ms(sil_ms)),
                                allow_silent_shift=self._is_silent_since(sil_ms),
                                done_seqs=self._done_seqs,
                                cur_seq=cur_def_seqs,
                            )
                            same_st_key = match_key if (match_key is not None and match_key != key) else None
                            prev_txt = self._done_keys.get(match_key) if match_key is not None else None
                            if txt and same_st_key is not None and prev_txt == txt:
                                pk0, pk1 = same_st_key if (isinstance(same_st_key, tuple) and len(same_st_key) == 2) else (None, None)
                                if isinstance(pk0, int) and isinstance(pk1, int) and pk1 > pk0:
                                    merged_st, merged_et = pk0, pk1
                                else:
                                    merged_st = eff_key_st if eff_key_st is not None else (pk0 if isinstance(pk0, int) else None)
                                    merged_et = eff_key_et if eff_key_et is not None else (pk1 if isinstance(pk1, int) else None)
                                store_key = (
                                    (merged_st, merged_et)
                                    if (merged_st is not None or merged_et is not None)
                                    else same_st_key
                                )
                                if store_key != same_st_key:
                                    orig_slot = self._done_slots.pop(same_st_key, same_st_key)
                                    orig_seqs = self._done_seqs.pop(same_st_key, ())
                                    merged_seqs = sorted((set(orig_seqs) if isinstance(orig_seqs, (set, frozenset, list, tuple)) else ({orig_seqs} if isinstance(orig_seqs, int) else set())) | cur_def_seqs)
                                    self._done_keys.pop(same_st_key, None)
                                    idx = self._done_order.index(same_st_key) if same_st_key in self._done_order else -1
                                    self._done_keys[store_key] = txt
                                    self._done_slots[store_key] = orig_slot
                                    if merged_seqs:
                                        self._done_seqs[store_key] = merged_seqs
                                    if idx >= 0:
                                        self._done_order[idx] = store_key
                                    else:
                                        self._done_order.append(store_key)
                                elif cur_def_seqs:
                                    prev_sq = self._done_seqs.get(same_st_key, ())
                                    self._done_seqs[same_st_key] = sorted((set(prev_sq) if isinstance(prev_sq, (set, frozenset, list, tuple)) else ({prev_sq} if isinstance(prev_sq, int) else set())) | cur_def_seqs)
                                if isinstance(merged_et, int):
                                    self.ended_ms = max(self.ended_ms, merged_et)
                                    self._finalized_audio_ms = max(self._finalized_audio_ms, merged_et)
                                elif self._fed_bytes > 0:
                                    self._finalized_audio_ms = max(
                                        self._finalized_audio_ms,
                                        self._span_end_ms_for_start(merged_st if isinstance(merged_st, int) else None),
                                    )
                            elif txt and prev_txt != txt:
                                is_rev = match_key is not None
                                if same_st_key is not None:
                                    pk0, pk1 = same_st_key if (isinstance(same_st_key, tuple) and len(same_st_key) == 2) else (None, None)
                                    merged_st = eff_key_st if eff_key_st is not None else (pk0 if isinstance(pk0, int) else None)
                                    merged_et = eff_key_et if eff_key_et is not None else (pk1 if isinstance(pk1, int) else None)
                                    store_key = (
                                        (merged_st, merged_et)
                                        if (merged_st is not None or merged_et is not None)
                                        else same_st_key
                                    )
                                    default_slot = (
                                        ("st", int(same_st_key[0]))
                                        if (isinstance(same_st_key, tuple) and len(same_st_key) == 2 and isinstance(same_st_key[0], int) and isinstance(same_st_key[1], int) and same_st_key[1] > same_st_key[0])
                                        else same_st_key
                                    )
                                    slot_key = self._done_slots.pop(same_st_key, default_slot)
                                    orig_seqs = self._done_seqs.pop(same_st_key, ())
                                    merged_seqs = sorted((set(orig_seqs) if isinstance(orig_seqs, (set, frozenset, list, tuple)) else ({orig_seqs} if isinstance(orig_seqs, int) else set())) | cur_def_seqs)
                                    self._done_keys.pop(same_st_key, None)
                                    idx = self._done_order.index(same_st_key) if same_st_key in self._done_order else -1
                                    self._done_keys[store_key] = txt
                                    self._done_slots[store_key] = slot_key
                                    if merged_seqs:
                                        self._done_seqs[store_key] = merged_seqs
                                    if idx >= 0:
                                        self._done_order[idx] = store_key
                                    else:
                                        self._done_order.append(store_key)
                                else:
                                    if is_rev:
                                        slot_key = self._done_slots.get(key, slot_key)
                                    self._done_keys[key] = txt
                                    self._done_slots[key] = slot_key
                                    if cur_def_seqs:
                                        prev_sq = self._done_seqs.get(key, ())
                                        self._done_seqs[key] = sorted((set(prev_sq) if isinstance(prev_sq, (set, frozenset, list, tuple)) else ({prev_sq} if isinstance(prev_sq, int) else set())) | cur_def_seqs)
                                    if not is_rev:
                                        self._done_order.append(key)
                                is_earlier_seg = is_rev or (et is not None and self._partial_end_ms > et_ms)
                                eff_st = st_ms
                                eff_et: int | None = et_ms if et is not None else None
                                if not is_earlier_seg:
                                    can_inherit = self._can_inherit_partial(txt, eff_et if eff_st is None else None, eff_st=eff_st)
                                    if can_inherit:
                                        if eff_st is None and self._partial_start_ms is not None:
                                            eff_st = self._partial_start_ms
                                        if eff_et is None and self._partial_end_ms > 0:
                                            eff_et = self._partial_end_ms
                                    self.partial = ""
                                    self._partial_start_ms = None
                                    self._partial_end_ms = 0
                                    saw_non_rev_def = True
                                self.ended_ms = max(self.ended_ms, et_ms, eff_et or 0)
                                if eff_et is not None:
                                    self._finalized_audio_ms = max(self._finalized_audio_ms, eff_et)
                                elif self._fed_bytes > 0:
                                    self._finalized_audio_ms = max(
                                        self._finalized_audio_ms,
                                        self._span_end_ms_for_start(eff_st),
                                    )
                                self._last_final_was_earlier_rev = is_earlier_seg
                                self._last_final_is_slot_rev = is_rev
                                self._last_final_slot_key = slot_key
                                cov_u = _covered_done_keys(self._done_keys, st, et, txt) if is_rev else []
                                self._last_final_covered_slots = tuple(
                                    self._done_slots.get(ck, ("st", int(ck[0]))) for ck in cov_u
                                )
                                self._last_final_start_ms = eff_st
                                self._last_final_end_ms = eff_et
                                if is_last and self.flush_partial_on_last:
                                    new_utts_items.append((txt, eff_st, eff_et, is_rev, slot_key))
                                else:
                                    self.on_final(txt)
                        elif txt:
                            # Do not re-open a stale non-definite partial pointing to an already-
                            # finalized interval (exact, same-start, end-only, or silent complementary/untimed).
                            sil_ms_live = frame_sil_ms
                            cur_live_seqs = (
                                self.seqs_in_ms(int(st) if st is not None else None, int(et) if et is not None else None)
                                if (st is not None or et is not None)
                                else set()
                            )
                            live_match_k = _match_done_key(
                                self._done_keys,
                                st,
                                et,
                                txt,
                                allow_untimed_echo=(not self._has_speech_after_ms(sil_ms_live)),
                                allow_silent_shift=self._is_silent_since(sil_ms_live),
                                done_seqs=self._done_seqs,
                                cur_seq=cur_live_seqs,
                                is_definite=False,
                            )
                            done_match_txt = self._done_keys.get(live_match_k) if live_match_k is not None else None
                            if done_match_txt is None and (st is not None or et is not None):
                                for pk, dv in self._done_keys.items():
                                    if not (isinstance(pk, tuple) and len(pk) == 2 and isinstance(pk[0], int) and isinstance(pk[1], int) and pk[1] > pk[0]):
                                        continue
                                    if st is not None and pk[0] == st and (et is None or et <= pk[1]):
                                        done_match_txt = dv
                                        break
                                    if st is None and et is not None and pk[1] == et:
                                        done_match_txt = dv
                                        break
                            if done_match_txt is not None and bare_alnum(done_match_txt):
                                continue
                            if self._is_silent_since(sil_ms_live) or (not self._has_speech_after_ms(sil_ms_live) and (st is None or et is None)):
                                done_w_live = _words(_joined_done())
                                cur_w_live = _words(txt)
                                if done_w_live and cur_w_live and _is_word_prefix_sublist(cur_w_live, done_w_live):
                                    continue
                            latest_live = txt
                            latest_live_start = int(st or 0) if st is not None else None
                            latest_live_end = int(et or 0) if et is not None else 0
                            live_items.append((latest_live, latest_live_start, latest_live_end))
                if top_txt and not is_last and not utts:
                    # Do not re-open a stale partial for text already finalized in `_done_order`;
                    # strip any already-finalized prefix so cumulative `result.text` keeps only the
                    # live unfinalized suffix.
                    done_now = _joined_done()
                    done_w = _words(done_now)
                    top_w = _words(top_txt)
                    is_stale_top_echo = bool(
                        done_w
                        and top_w
                        and (
                            top_w == done_w
                            or (_is_word_prefix_sublist(top_w, done_w) and not self._has_speech_after_ms(max(self.ended_ms, self._finalized_audio_ms)))
                        )
                    )
                    if top_txt != done_now and not is_stale_top_echo:
                        if done_now and top_txt.startswith(done_now) and not (
                            done_now[-1].isalnum() and top_txt[len(done_now)].isalnum()
                        ):
                            latest_live = top_txt[len(done_now) :].strip()
                        else:
                            latest_live = top_txt
                        latest_live_start = None
                        latest_live_end = 0
                        if latest_live:
                            live_items.append((latest_live, None, 0))
            if is_last:
                if self.flush_partial_on_last:
                    ordered_live = [
                        item
                        for _, item in sorted(
                            enumerate(live_items),
                            key=lambda pair: (
                                pair[1][1] if pair[1][1] is not None else (pair[1][2] if pair[1][2] > 0 else 10**9),
                                pair[0],
                            ),
                        )
                    ]
                    tail_items: list[tuple[str, int | None, int]] = []
                    if ordered_live:
                        for l_txt, l_st, l_et in ordered_live:
                            if len(ordered_live) == 1 and l_st is None and self._can_inherit_partial(l_txt, l_et or None):
                                tail_items.append((l_txt, self._partial_start_ms, l_et or self._partial_end_ms))
                            else:
                                tail_items.append((l_txt, l_st, l_et))
                    elif (self.partial or "").strip():
                        p_txt = (self.partial or "").strip()
                        can_p = self._can_inherit_partial(
                            p_txt,
                            self._partial_end_ms or None,
                            eff_st=self._partial_start_ms,
                        )
                        tail_items.append(
                            (
                                p_txt,
                                self._partial_start_ms if can_p else None,
                                self._partial_end_ms if can_p else 0,
                            )
                        )
                    self.partial = ""
                    self._partial_start_ms = None
                    self._partial_end_ms = 0
                    self._last_live_batch = ()
                    # When this terminal frame revises a historical slot alongside another utterance
                    # or trailing partial(s), emit each segment individually so revision identity and
                    # post-PTT chronology are never lost; otherwise keep all brand-new fragments
                    # (including multiple nondefinite live items!) combined atomically.
                    if any(item[3] for item in new_utts_items):
                        for u_txt, u_st, u_et, u_rev, u_slot in new_utts_items:
                            self._last_final_was_earlier_rev = u_rev
                            self._last_final_is_slot_rev = u_rev
                            self._last_final_slot_key = u_slot
                            self._last_final_start_ms = u_st
                            self._last_final_end_ms = u_et
                            self.on_final(u_txt)
                        for t_txt, t_st, t_et in tail_items:
                            self._untimed_seq += 1
                            k = ("untimed", self._untimed_seq)
                            self._done_keys[k] = t_txt
                            t_sqs = (
                                self.seqs_in_ms(t_st, t_et or None)
                                if (t_st is not None or t_et > 0)
                                else ({sq for _, sq in self._seq_spans[-1:] if sq > 0} or set())
                            )
                            if t_sqs:
                                self._done_seqs[k] = sorted(t_sqs)
                            self._done_order.append(k)
                            self._last_final_was_earlier_rev = False
                            self._last_final_is_slot_rev = False
                            self._last_final_slot_key = ("st", t_st) if (t_st is not None and t_et > t_st) else None
                            self._last_final_start_ms = t_st
                            self._last_final_end_ms = t_et or None
                            self.on_final(t_txt)
                    else:
                        comb_starts = [u_st for u_txt, u_st, _u_et, _r, _s in new_utts_items if bare_alnum(u_txt) and u_st is not None]
                        comb_ends = [u_et for u_txt, _u_st, u_et, _r, _s in new_utts_items if bare_alnum(u_txt) and u_et is not None and u_et > 0]
                        for t_txt, t_st, t_et in tail_items:
                            if bare_alnum(t_txt):
                                if t_st is not None:
                                    comb_starts.append(t_st)
                                if t_et > 0:
                                    comb_ends.append(t_et)
                        self._last_final_was_earlier_rev = False
                        self._last_final_is_slot_rev = False
                        self._last_final_slot_key = new_utts_items[0][4] if (not tail_items and len(new_utts_items) == 1) else None
                        self._last_final_start_ms = min(comb_starts) if comb_starts else None
                        last_tail_et = max((t_et for _, _, t_et in tail_items if t_et > 0), default=0)
                        self._last_final_end_ms = max(comb_ends) if comb_ends else (last_tail_et or None)
                        parts = [p for p in (*(item[0] for item in new_utts_items), *(t[0] for t in tail_items)) if p]
                        if parts:
                            combined = " ".join(parts).strip()
                            for t_txt, t_st, t_et in tail_items:
                                self._untimed_seq += 1
                                k = ("untimed", self._untimed_seq)
                                self._done_keys[k] = t_txt
                                t_sqs = (
                                    self.seqs_in_ms(t_st, t_et or None)
                                    if (t_st is not None or t_et > 0)
                                    else ({sq for _, sq in self._seq_spans[-1:] if sq > 0} or set())
                                )
                                if t_sqs:
                                    self._done_seqs[k] = t_sqs
                                self._done_order.append(k)
                            self.on_final(combined)
                elif latest_live:
                    self.partial = latest_live
                    self._partial_start_ms = latest_live_start
                    self._partial_end_ms = latest_live_end
                return
            if live_items:
                first_w = _words(self._first_verbal_partial) if (
                    bare_alnum(self._first_verbal_partial)
                    and self._first_verbal_start_ms is None
                    and self._first_verbal_end_ms == 0
                ) else []
                has_untimed_first = bool(
                    len(live_items) >= 2
                    and first_w
                    and any(
                        it_st is None and it_et == 0 and _words(it_txt) == first_w
                        for it_txt, it_st, it_et in live_items
                    )
                )
                ordered_live = [
                    item
                    for _, item in sorted(
                        enumerate(live_items),
                        key=lambda pair: (
                            -1
                            if (
                                has_untimed_first
                                and pair[1][1] is None
                                and pair[1][2] == 0
                                and _words(pair[1][0]) == first_w
                            )
                            else (pair[1][1] if pair[1][1] is not None else (pair[1][2] if pair[1][2] > 0 else 10**9)),
                            pair[0],
                        ),
                    )
                ]
                batch_key = tuple(ordered_live)
                emit_live = ordered_live if (len(ordered_live) == 1 or batch_key != self._last_live_batch) else ordered_live[-1:]
                self._last_live_batch = batch_key
                self._in_multi_live_batch = len(live_items) >= 2
                self._in_multi_live_batch_with_first = has_untimed_first
                if len(live_items) >= 2:
                    self._live_batch_seq += 1
                    self._cur_live_batch_id = self._live_batch_seq
                    for item_txt, item_st, item_et in emit_live:
                        iw = _words(item_txt)
                        for e in self._seen_verbal_partials:
                            if _words(e["text"]) == iw and e["st"] == item_st and e["et"] == item_et:
                                e["bid"] = self._cur_live_batch_id
                else:
                    self._cur_live_batch_id = 0
                try:
                    for item_txt, item_st, item_et in emit_live:
                        if item_txt != self.partial:
                            prev_st, prev_et = self._partial_start_ms, self._partial_end_ms
                            keep_timing = (
                                item_st is None
                                and item_et == 0
                                and self._partial_start_ms is not None
                                and self._can_inherit_partial(item_txt, None)
                            )
                            self.partial = item_txt
                            if not keep_timing:
                                self._partial_start_ms = item_st
                                self._partial_end_ms = item_et
                                if (
                                    prev_et > 0
                                    and item_et > 0
                                    and item_et < prev_et
                                    and (item_st is None or prev_st is None or item_st == prev_st)
                                    and self._max_verbal_partial_end_ms == prev_et
                                ):
                                    self._max_verbal_partial_end_ms = item_et
                            if (
                                bare_alnum(item_txt)
                                and item_st is not None
                                and (not self.has_pre_drop_bound or item_st < self.pre_drop_ms)
                                and self._partial_end_ms > self._max_verbal_partial_end_ms
                            ):
                                self._max_verbal_partial_end_ms = self._partial_end_ms
                            self.on_partial(item_txt)
                        else:
                            prev_st, prev_et = self._partial_start_ms, self._partial_end_ms
                            notify_again = False
                            if item_st is not None:
                                if prev_st is None or item_st != prev_st:
                                    self._partial_start_ms = item_st
                                    self._partial_end_ms = item_et
                                    if (
                                        prev_et > 0
                                        and item_et > 0
                                        and item_et < prev_et
                                        and item_st < prev_et
                                        and (prev_st is None or item_et > prev_st)
                                        and self._max_verbal_partial_end_ms == prev_et
                                    ):
                                        self._max_verbal_partial_end_ms = item_et
                                    notify_again = True
                                elif item_et > 0 and item_et != prev_et:
                                    self._partial_end_ms = item_et
                                    if prev_et > 0 and item_et < prev_et and self._max_verbal_partial_end_ms == prev_et:
                                        self._max_verbal_partial_end_ms = item_et
                                    if prev_et == 0 or item_et < prev_et:
                                        notify_again = True
                            elif item_et > 0 and (
                                prev_et == 0
                                or item_et < prev_et
                                or (prev_st is not None and item_et <= prev_st)
                            ):
                                self._partial_start_ms = None
                                self._partial_end_ms = item_et
                                if prev_et > 0 and item_et < prev_et and self._max_verbal_partial_end_ms == prev_et:
                                    self._max_verbal_partial_end_ms = item_et
                                notify_again = True
                            elif item_et > self._partial_end_ms and (
                                self._has_post_drop_speech_burst()
                                or (self.has_pre_drop_bound and item_et > self.pre_drop_ms)
                            ):
                                # An identical end-only partial extending past the pre-drop region / after a
                                # fresh speech burst MUST NOT retain the old start or widen pre_drop_ms!
                                self._partial_start_ms = None
                                self._partial_end_ms = item_et
                                notify_again = True
                            elif item_et > self._partial_end_ms:
                                self._partial_end_ms = item_et
                                if prev_et == 0:
                                    notify_again = True
                            if (
                                bare_alnum(item_txt)
                                and item_st is not None
                                and (not self.has_pre_drop_bound or item_st < self.pre_drop_ms)
                                and self._partial_end_ms > self._max_verbal_partial_end_ms
                            ):
                                self._max_verbal_partial_end_ms = self._partial_end_ms
                            if notify_again:
                                self.on_partial(item_txt)
                finally:
                    self._in_multi_live_batch = False
                    self._in_multi_live_batch_with_first = False
                    self._cur_live_batch_id = 0
            elif saw_utt and not latest_live and self.partial:
                if saw_non_rev_def and (self._partial_end_ms == 0 or max_def_end >= self._partial_end_ms):
                    self.partial = ""
                    self._partial_start_ms = None
                    self._partial_end_ms = 0
                    self._last_live_batch = ()


class Utterance:
    """Push-to-talk single utterance capture."""

    def __init__(self, cfg: dict, corpus: dict | None, on_partial: Callable[[str], None]):
        self.finals: list[str] = []
        self.text = ""
        self.on_partial = on_partial
        self.stream = Stream(cfg, corpus, self._partial, self.finals.append)

    @property
    def error(self) -> str | None:
        return self.stream.error

    def _partial(self, text: str) -> None:
        self.text = "".join(self.finals) + text
        self.on_partial(self.text)

    def start(self) -> None:
        self.stream.start()

    def feed(self, pcm: bytes) -> None:
        self.stream.feed(pcm)

    async def finish(self) -> str:
        self.stream.feed(b"\x00\x00" * 6400)
        self.stream.end()
        await self.stream.wait()
        # Use deduplicated/revised ordered utterances from stream._done_keys when available
        # so a revised same-timestamp final replaces the earlier draft instead of concatenating!
        if self.stream._done_order:
            ordered = [self.stream._done_keys[k] for k in self.stream._done_order if self.stream._done_keys.get(k)]
            joined = " ".join(x.strip() for x in ordered if x.strip()).strip()
        else:
            joined = " ".join(x.strip() for x in self.finals if x.strip()).strip()
        tail = (self.stream.partial or "").strip()
        if tail and (not joined or not joined.endswith(tail)):
            joined = f"{joined} {tail}".strip() if joined else tail
        return joined

    def cancel(self) -> None:
        self.stream.end()
        if self.stream.task:
            self.stream.task.cancel()


class Listener:
    """Persistent always-listening ASR stream with zero-drop fast reconnect and idle corpus refresh."""

    MAX_SESSION_S = 540
    CORPUS_REFRESH_S = 90
    BYTES_PER_MS = 32
    KEPT = 20_000 * BYTES_PER_MS
    REPLAY_MAX_BYTES = 1800 * BYTES_PER_MS
    REPLAY_SETTLE_S = 1.5
    REPLAY_CONNECT_CAP_S = 9.0
    TRIES = 3

    def __init__(self, cfg: dict, corpus: Callable[[], dict], on_speech, on_partial, on_final, log=print, on_refused=lambda: None):
        self.cfg = cfg
        self.corpus = corpus
        self.on_speech, self.on_partial, self.on_final = on_speech, on_partial, on_final
        self.log, self.on_refused = log, on_refused
        self.on_settled: Callable[[], None] = lambda: None
        self.on_speech_lost: Callable[..., None] = lambda *a: None
        self.on_replay_queued: Callable[[], None] = lambda: None
        self.last_lost_cutoff: int | None = None
        self.refusals = 0
        self._drops = 0
        self.stream: Stream | None = None
        self.started = 0.0
        self.last_final_at = 0.0
        self._corpus_fp = ""
        self.talking = False
        self.closed = False
        self._reconnecting = False
        self._pending_replay = False
        self._had_replay = False
        self._verbal_partial_seen = False
        self._verbal_interrupted = False
        self._replay_until = 0.0
        self._replay_timer: asyncio.TimerHandle | None = None
        self._drop_buf = bytearray()
        self._drop_spans: list[tuple[int, int]] = []
        self._drop_marks: list[tuple[int, int]] = []
        self._pre_drop_bytes = 0
        self._has_pre_drop_bound = False
        self._pre_drop_exact_end = False
        self._pre_drop_seq: int | None = None
        self._pre_drop_partial = ""
        self._pre_drop_later_peers: tuple[str, ...] = ()
        self._watch: asyncio.Task | None = None
        self.sound = bytearray()
        self._sound_spans: list[tuple[int, int]] = []
        self.fed = 0

    def mark_event(self, seq: int) -> None:
        if seq <= 0 or self.closed:
            return
        if self._reconnecting or self.stream is None:
            self._drop_marks.append((len(self._drop_buf), seq))
        elif hasattr(self.stream, "mark_event"):
            self.stream.mark_event(seq)

    def _cancel_replay_timer(self) -> None:
        if self._replay_timer:
            self._replay_timer.cancel()
            self._replay_timer = None

    def _on_replay_sent(self) -> None:
        if self.closed or self.talking or self._reconnecting:
            return
        if self._replay_until > 0.0 or self._verbal_interrupted:
            loop = asyncio.get_running_loop()
            self._cancel_replay_timer()
            self._replay_until = loop.time() + self.REPLAY_SETTLE_S
            self._replay_timer = loop.call_later(self.REPLAY_SETTLE_S + 0.01, self._replay_done)

    def _replay_cutoff_seq(self, *, pre_drop_only: bool = False) -> int | None:
        s = self.stream
        if s is not None:
            has_bound = bool(getattr(s, "has_pre_drop_bound", False))
            if pre_drop_only and has_bound:
                bound_ms = int(getattr(s, "pre_drop_ms", 0) or 0)
                if bound_ms <= 0:
                    return getattr(s, "pre_drop_seq", None)
                if hasattr(s, "seq_at_ms"):
                    try:
                        found = s.seq_at_ms(None, bound_ms, ignore_marks=True)
                    except TypeError:
                        found = s.seq_at_ms(None, bound_ms)
                    if found is not None:
                        return found
                return getattr(s, "pre_drop_seq", None)
            if hasattr(s, "seq_at_ms"):
                bound_ms = int(getattr(s, "pre_drop_ms", 0) or 0) if pre_drop_only else 0
                if bound_ms <= 0:
                    bound_ms = int(getattr(s, "replay_ms", 0) or 0)
                if bound_ms > 0:
                    try:
                        found = s.seq_at_ms(None, bound_ms, ignore_marks=True)
                    except TypeError:
                        found = s.seq_at_ms(None, bound_ms)
                    if found is not None:
                        return found
                if getattr(s, "_seq_spans", None):
                    for _, sq in reversed(s._seq_spans):
                        if sq > 0:
                            return sq
            if getattr(s, "pre_drop_seq", None) is not None:
                return s.pre_drop_seq
        if self._drop_spans:
            for _, sq in reversed(self._drop_spans):
                if sq > 0:
                    return sq
        return self._pre_drop_seq

    def _emit_speech_lost(self, cutoff: int | None) -> None:
        self.last_lost_cutoff = cutoff
        try:
            self.on_speech_lost(cutoff)
        except TypeError:
            self.on_speech_lost()

    def _replay_done(self) -> None:
        self._replay_timer = None
        if not self.closed and not self.talking and not self._reconnecting:
            lost_verbal = self._verbal_interrupted
            had_replay = self._had_replay
            cutoff = self._replay_cutoff_seq()
            self._verbal_interrupted = False
            self._verbal_partial_seen = False
            self._had_replay = False
            self._replay_until = 0.0
            if had_replay or lost_verbal:
                # Retire the expired replay stream so delayed pre-drop finals can NEVER
                # arrive later as fresh commands or supersede newer PTT input!
                self.reset_stream()
            if lost_verbal:
                self._emit_speech_lost(cutoff)
            else:
                self.on_settled()

    @property
    def speech_pending(self) -> bool:
        """True while the user is mid-utterance, reconnecting, or replaying buffered speech."""
        if self.closed:
            return False
        if self.talking or self._reconnecting or self._pending_replay or self._verbal_interrupted or bool(self._drop_buf):
            return True
        if self._replay_until > 0.0:
            try:
                if asyncio.get_running_loop().time() < self._replay_until:
                    return True
            except RuntimeError:
                pass
            self._replay_until = 0.0
        return False

    def start(self) -> None:
        self._new()

    def _new(self, rest: bytes = b"") -> None:
        old = self.stream
        was_reconnecting = self._reconnecting
        corp = self.corpus()
        self._corpus_fp = json.dumps(corp, sort_keys=True, ensure_ascii=False) if corp else ""
        s = Stream(
            self.cfg,
            corp,
            lambda t: s is self.stream and self._partial(t),
            lambda t: s is self.stream and self._final(t),
        )
        s.flush_partial_on_last = True
        s.on_replay_sent = lambda s=s: s is self.stream and self._on_replay_sent()
        self.stream, self.sound, self.fed = s.start(), bytearray(), 0
        self._sound_spans = []
        self._cancel_replay_timer()
        drop_len = len(self._drop_buf)
        replay = bytes(self._drop_buf) + rest if drop_len else rest
        raw_spans = list(self._drop_spans)
        raw_marks = list(self._drop_marks)
        pre_bytes = self._pre_drop_bytes
        has_bound = self._has_pre_drop_bound
        pre_exact_end = self._pre_drop_exact_end
        pre_seq = self._pre_drop_seq
        pre_part = self._pre_drop_partial
        pre_later_peers = self._pre_drop_later_peers
        self._drop_buf.clear()
        self._drop_spans.clear()
        self._drop_marks.clear()
        self._pre_drop_bytes = 0
        self._has_pre_drop_bound = False
        self._pre_drop_exact_end = False
        self._pre_drop_seq = None
        self._pre_drop_partial = ""
        self._pre_drop_later_peers = ()
        need_settle = bool(replay) or self._pending_replay or self._verbal_interrupted
        self._had_replay = bool(replay)
        self._reconnecting = False
        self._pending_replay = False
        if len(replay) > self.REPLAY_MAX_BYTES:
            cut = len(replay) - self.REPLAY_MAX_BYTES
            raw_spans = _slice_spans(raw_spans, cut, len(replay))
            raw_marks = [(max(0, off - cut), sq) for off, sq in raw_marks]
            pre_bytes = max(0, pre_bytes - cut)
            replay = replay[cut:]
        else:
            raw_spans = _slice_spans(raw_spans, 0, len(replay))
        loop = asyncio.get_running_loop()
        self.started = loop.time()
        s.has_pre_drop_bound = has_bound or self._verbal_interrupted
        s._pre_drop_exact_end = pre_exact_end
        s.pre_drop_seq = pre_seq
        s.pre_drop_partial = pre_part
        s.pre_drop_later_peers = pre_later_peers
        if raw_marks and hasattr(s, "_event_marks"):
            s._event_marks.extend(raw_marks)
        if replay:
            s.replay_ms = len(replay) // self.BYTES_PER_MS
            s.pre_drop_ms = (pre_bytes // self.BYTES_PER_MS) if s.has_pre_drop_bound else s.replay_ms
            s._pre_drop_coarse_ms = s.pre_drop_ms
            self._feed_spans(replay, raw_spans)
            self.on_replay_queued()
        elif s.has_pre_drop_bound:
            s.pre_drop_ms = 0
            s._pre_drop_coarse_ms = 0
        if self._verbal_interrupted or need_settle:
            # Hold across slow socket ACK + replay; _on_replay_sent tightens to REPLAY_SETTLE_S once wire replay leaves.
            # Verbal interrupted expiry calls on_speech_lost() so unresolved pre-drop speech NEVER authorizes older work!
            cap_s = self.REPLAY_CONNECT_CAP_S if replay else self.REPLAY_SETTLE_S
            self._replay_until = self.started + cap_s
            self._replay_timer = loop.call_later(cap_s + 0.01, self._replay_done)
        else:
            self._replay_until = 0.0
            if was_reconnecting:
                self.on_settled()
        self._watch = asyncio.create_task(self._watch_stream(self.stream))
        if old:
            old.end()

    async def _watch_stream(self, s: Stream) -> None:
        await s.wait(timeout=10**6)
        if not self.closed and s is self.stream:
            partial_txt = str(getattr(s, "partial", "") or "")
            had_stream_verbal = bool(self._verbal_partial_seen or bare_alnum(partial_txt))
            if had_stream_verbal:
                self._verbal_interrupted = True
            self.refusals = self.refusals + 1 if refused(s.error) else 0
            if self.refusals >= self.TRIES:
                self.log(f"listener: session ended ({s.error}), giving up")
                lost_verbal = self._verbal_interrupted
                cutoff = self._replay_cutoff_seq()
                self._cancel_replay_timer()
                self._drop_buf.clear()
                self._drop_spans.clear()
                self._drop_marks.clear()
                self._pre_drop_bytes = 0
                self._has_pre_drop_bound = False
                self._pre_drop_exact_end = False
                self._pre_drop_seq = None
                self._pre_drop_later_peers = ()
                self._reconnecting = False
                self._pending_replay = False
                self._verbal_partial_seen = False
                self._verbal_interrupted = False
                self._replay_until = 0.0
                self.talking = False
                self.closed = True
                if lost_verbal:
                    self._emit_speech_lost(cutoff)
                else:
                    self.on_settled()
                self.on_refused()
                return
            self._drops += 1
            was_talking = self.talking or self._verbal_partial_seen or bool(partial_txt)
            self._verbal_partial_seen = False
            self._cancel_replay_timer()
            self._reconnecting = True
            self.talking = False
            self._pending_replay = was_talking or self._verbal_interrupted or bool(self._drop_buf)
            # Snapshot unfinalized pre-drop audio (since last ended_ms, converting server wire time to
            # captured audio bytes so writer keepalives never clip unfinalized speech!) WITH exact
            # capture-sequence spans so replayed audio always preserves original capture order!
            ended_ms = int(getattr(s, "ended_ms", 0) or 0)
            if ended_ms > 0 and hasattr(s, "wire_ms_to_captured_bytes"):
                ended_cap = s.wire_ms_to_captured_bytes(ended_ms)
            else:
                ended_cap = ended_ms * self.BYTES_PER_MS
            pre_drop, pre_spans, abs_start = self._since_with_spans_bytes(ended_cap if ended_ms > 0 else 0)
            prev_has_bound = bool(getattr(s, "has_pre_drop_bound", False))
            prev_pre_ms = int(getattr(s, "pre_drop_ms", 0) or 0)
            prev_pre_seq = getattr(s, "pre_drop_seq", None)
            prev_pre_part = str(getattr(s, "pre_drop_partial", "") or "")
            max_p_end = int(getattr(s, "_max_verbal_partial_end_ms", 0) or 0)
            if prev_has_bound:
                # Re-hearing the interrupted partial inside [0, prev_pre_ms] MUST NOT expand the
                # pre-drop bound to include later fresh audio captured before a second drop; honor
                # any corrected replay end and the earliest unresolved partial's narrowed end.
                replay_end = int(getattr(s, "_replay_matched_end_ms", 0) or 0)
                first_v_end = int(getattr(s, "_first_verbal_end_ms", 0) or 0)
                if replay_end > 0:
                    cur_v_end = min(first_v_end, replay_end) if first_v_end > 0 else replay_end
                else:
                    cur_v_end = first_v_end if first_v_end > 0 else max_p_end
                eff_ms = max(prev_pre_ms, cur_v_end) if had_stream_verbal else prev_pre_ms
                eff_cap = s.wire_ms_to_captured_bytes(eff_ms) if (eff_ms > 0 and hasattr(s, "wire_ms_to_captured_bytes")) else (eff_ms * self.BYTES_PER_MS)
                pre_mark = max(0, min(len(pre_drop), eff_cap - abs_start))
                if eff_ms <= prev_pre_ms:
                    pre_seq = prev_pre_seq
                else:
                    sub = _slice_spans(pre_spans, 0, pre_mark)
                    nz = [sq for _, sq in sub if sq > 0]
                    pre_seq = nz[-1] if nz else prev_pre_seq
                if pre_seq is None and pre_mark > 0 and pre_spans:
                    nz = [sq for _, sq in _slice_spans(pre_spans, 0, pre_mark) if sq > 0]
                    if nz:
                        pre_seq = nz[-1]
                pre_part = partial_txt if (bare_alnum(partial_txt) and not prev_pre_part) else (prev_pre_part or partial_txt)
                later_peers = tuple(getattr(s, "pre_drop_later_peers", ()) or ())
                exact_end = bool(getattr(s, "_pre_drop_exact_end", False) or getattr(s, "_replay_matched_end_ms", 0) > 0)
            else:
                pre_mark = len(pre_drop)
                nz = [sq for _, sq in pre_spans if sq > 0]
                if not nz:
                    nz = [sq for _, sq in self._sound_spans if sq > 0]
                pre_seq = nz[-1] if nz else prev_pre_seq
                first_part = str(getattr(s, "_first_verbal_partial", "") or "")
                pre_part = first_part if bare_alnum(first_part) else (partial_txt if bare_alnum(partial_txt) else prev_pre_part)
                seen_list = list(getattr(s, "_seen_verbal_partials", ()) or ())
                first_w = _words(first_part)
                first_ord = getattr(s, "_first_verbal_ord", None)
                first_st = getattr(s, "_first_verbal_start_ms", None)
                first_sq = getattr(s, "_first_verbal_seq", None)
                first_end = int(getattr(s, "_first_verbal_end_ms", 0) or 0)

                def _is_distinct_seen_peer(e: dict) -> bool:
                    if not bare_alnum(e.get("text", "")):
                        return False
                    if first_ord is not None and e.get("ord") == first_ord:
                        return False
                    if _words(e["text"]) != first_w:
                        return True
                    # Preserve temporally or capture-separate later peers even when normalized words repeat!
                    if e.get("st") is not None and (first_st is None or e["st"] > first_st):
                        return True
                    if int(e.get("et") or 0) > 0 and first_end > 0 and int(e["et"]) > first_end:
                        return True
                    if e.get("sq") is not None and first_sq is not None and e["sq"] > first_sq:
                        return True
                    return False

                later_peers = (
                    tuple(dict.fromkeys(e["text"] for e in seen_list if _is_distinct_seen_peer(e)))
                    if (had_stream_verbal and first_w)
                    else ()
                )
                exact_end = False
                if had_stream_verbal:
                    # Bound pre_drop_ms and pre_drop_seq strictly to the earliest unresolved partial's
                    # own speech span and timed end; never let a later different partial overwrite the
                    # earliest unresolved partial's text or falsely mark a coarse boundary exact.
                    if bare_alnum(first_part):
                        part_end_ms = first_end
                    else:
                        part_end_ms = first_end if (first_sq is not None and first_end > 0) else max(int(getattr(s, "_partial_end_ms", 0) or 0), max_p_end)
                    inferred_from_peer = False
                    if part_end_ms == 0 and seen_list and first_w:
                        # An open-ended earliest partial cannot extend past a distinct later peer's start time,
                        # though an inferred upper bound remains inexact so peer jitter still triggers later-peer loss.
                        next_starts = [
                            e["st"]
                            for e in seen_list
                            if _is_distinct_seen_peer(e)
                            and e.get("st") is not None
                            and (first_st is None or e["st"] > first_st)
                        ]
                        if next_starts:
                            part_end_ms = min(next_starts)
                            inferred_from_peer = True
                    part_sq: int | None = first_sq
                    if part_sq is None and part_end_ms > 0 and hasattr(s, "seq_at_ms"):
                        part_sq = s.seq_at_ms(getattr(s, "_partial_start_ms", None), part_end_ms, ignore_marks=True)
                    span_end: int | None = None
                    if part_sq is not None and pre_spans:
                        seen_part = False
                        for off, sq in pre_spans:
                            if sq == part_sq:
                                seen_part = True
                            elif seen_part:
                                span_end = off
                                break
                        if span_end is None:
                            for off, sq in pre_spans:
                                if sq > part_sq:
                                    span_end = off
                                    break
                    if part_end_ms > 0 and hasattr(s, "wire_ms_to_captured_bytes"):
                        part_end_rel = max(0, s.wire_ms_to_captured_bytes(part_end_ms) - abs_start)
                        if span_end is not None and part_end_rel > 0:
                            span_end = min(span_end, part_end_rel)
                        elif span_end is None and 0 < part_end_rel < len(pre_drop):
                            # Always honor the interrupted partial's own timed end even when
                            # continuous ambient noise kept the capture sequence active past it.
                            span_end = part_end_rel
                    if span_end is not None and span_end < pre_mark:
                        pre_mark = span_end
                        exact_end = not inferred_from_peer
                        if part_sq is not None:
                            pre_seq = part_sq
                    elif part_end_ms > 0:
                        exact_end = not inferred_from_peer
            self._has_pre_drop_bound = self._verbal_interrupted
            self._pre_drop_exact_end = exact_end if self._verbal_interrupted else False
            self._pre_drop_seq = pre_seq
            self._pre_drop_partial = pre_part if self._verbal_interrupted else ""
            self._pre_drop_later_peers = later_peers if self._verbal_interrupted else ()
            # Preserve outgoing stream's external event marks (e.g., PTT boundaries) across replay!
            out_marks: list[tuple[int, int]] = []
            ka_spans = getattr(s, "_keepalive_spans", ())
            for m_wire, m_sq in getattr(s, "_event_marks", ()):
                ka_before = sum(min(n, m_wire - off) for off, n in ka_spans if off < m_wire)
                m_cap = max(0, m_wire - ka_before)
                if m_cap >= abs_start:
                    out_marks.append((m_cap - abs_start, m_sq))
            if pre_drop:
                if len(pre_drop) > self.REPLAY_MAX_BYTES:
                    cut = len(pre_drop) - self.REPLAY_MAX_BYTES
                    pre_spans = _slice_spans(pre_spans, cut, len(pre_drop))
                    out_marks = [(max(0, off - cut), sq) for off, sq in out_marks if off >= cut]
                    pre_mark = max(0, pre_mark - cut)
                    pre_drop = pre_drop[cut:]
                p_len = len(pre_drop)
                merged_spans = pre_spans + [(off + p_len, sq) for off, sq in self._drop_spans]
                shifted_marks = out_marks + [(off + p_len, sq) for off, sq in self._drop_marks]
                self._drop_buf = bytearray(pre_drop) + self._drop_buf
                tot = len(self._drop_buf)
                if tot > self.REPLAY_MAX_BYTES:
                    cut = tot - self.REPLAY_MAX_BYTES
                    self._drop_spans = _slice_spans(merged_spans, cut, tot)
                    self._drop_marks = [(max(0, off - cut), sq) for off, sq in shifted_marks if off >= cut]
                    self._pre_drop_bytes = max(0, pre_mark - cut)
                    del self._drop_buf[:cut]
                else:
                    self._drop_spans = _slice_spans(merged_spans, 0, tot)
                    self._drop_marks = shifted_marks
                    self._pre_drop_bytes = pre_mark
                self.on_replay_queued()
            else:
                if out_marks:
                    self._drop_marks = out_marks + self._drop_marks
                self._pre_drop_bytes = 0
                if self._verbal_interrupted:
                    self.on_replay_queued()
            delay = 0.15 if self._drops == 1 else (0.5 if self._drops == 2 else 1.5)
            self.log(f"listener: session ended ({s.error or 'closed'}), reconnecting in {delay:.2f}s")
            await asyncio.sleep(delay)
            if not self.closed and s is self.stream:
                self._new()

    def _partial(self, text: str) -> None:
        self.refusals = 0
        self._drops = 0
        has_words = bool(bare_alnum(text))
        if not has_words and self._verbal_interrupted:
            # Nonverbal punctuation partial ('...') during interrupted-verbal replay MUST NOT set
            # talking=True (which would prevent _replay_done() from firing on_speech_lost() & rotating the stream!).
            self.on_partial(text)
            return
        if has_words and self._verbal_interrupted:
            s = self.stream
            p_start = getattr(s, "_partial_start_ms", None) if s else None
            p_end = int(getattr(s, "_partial_end_ms", 0) or 0) if s else 0
            has_bound = bool(getattr(s, "has_pre_drop_bound", False)) if s else False
            bound_ms = int(getattr(s, "pre_drop_ms", 0) or 0) if has_bound else int(getattr(s, "replay_ms", 0) or 0) if s else 0
            pre_part = str(getattr(s, "pre_drop_partial", "") or "") if s else ""
            later_peers = tuple(getattr(s, "pre_drop_later_peers", ()) or ()) if s else ()
            is_later_peer = bool(
                later_peers
                and (
                    _is_later_peer_text(pre_part, later_peers, text)
                    or ((p_end == 0 or p_end > bound_ms) and (_words(text) != _words(pre_part) or any(_words(lp) == _words(pre_part) for lp in later_peers)))
                )
            )
            majority_after_bound = bool(
                (has_bound or bound_ms > 0)
                and p_start is not None
                and p_end > bound_ms
                and (p_end - bound_ms) > max(0, bound_ms - p_start)
            )
            matches_pre_drop = bool(p_start is None and p_end == 0 and pre_part and _same_utterance_text(pre_part, text) and not is_later_peer)
            beyond_pre_drop = bool(
                (has_bound and bound_ms == 0)
                or (p_start is not None and (has_bound or bound_ms > 0) and p_start >= bound_ms)
                or majority_after_bound
                or (p_start is None and not matches_pre_drop and p_end > 0 and (has_bound or bound_ms > 0) and p_end > bound_ms)
                or (
                    s is not None
                    and (has_bound or bound_ms > 0)
                    and pre_part
                    and (
                        (is_later_peer and (p_end == 0 or p_end > bound_ms))
                        or (
                            (p_end == 0 or p_end > bound_ms)
                            and not getattr(s, "_pre_drop_exact_end", True)
                            and not _same_utterance_text(pre_part, text)
                        )
                    )
                )
            )
            if beyond_pre_drop:
                # Fresh verbal speech started strictly beyond (or extends untimed beyond) the pre-drop
                # audio buffer: the interrupted pre-drop speech never resolved -> declare it lost!
                cutoff = self._replay_cutoff_seq(pre_drop_only=True)
                self._cancel_replay_timer()
                self._verbal_interrupted = False
                self._verbal_partial_seen = False
                self._had_replay = False
                self._replay_until = 0.0
                if s is not None:
                    s.has_pre_drop_bound = False
                    s.pre_drop_later_peers = ()
                    s._lost_cutoff_seq = max(int(getattr(s, "_lost_cutoff_seq", 0) or 0), int(cutoff or 0))
                    s._lost_cutoff_ms = max(int(getattr(s, "_lost_cutoff_ms", 0) or 0), int(bound_ms or 0))
                    s._first_verbal_seq = None
                    s._first_verbal_partial = ""
                    s._first_verbal_start_ms = None
                    s._first_verbal_end_ms = 0
                    if hasattr(s, "_seen_verbal_partials"):
                        s._seen_verbal_partials.clear()
                self._emit_speech_lost(cutoff)
            elif (
                s is not None
                and p_end > 0
                and not is_later_peer
                and (not pre_part or _related_replay_utterance(pre_part, text))
                and (
                    (
                        not getattr(s, "_pre_drop_exact_end", False)
                        and (p_start is None or p_start < getattr(s, "_pre_drop_coarse_ms", bound_ms))
                        and p_end <= getattr(s, "_pre_drop_coarse_ms", bound_ms)
                    )
                    or (
                        getattr(s, "_pre_drop_exact_end", False)
                        and (p_start is None or p_start < p_end)
                        and p_end <= s.pre_drop_ms
                    )
                )
            ):
                # Tighten or confirm pre_drop_ms directly whenever replay supplies or narrows
                # the timed end of the interrupted utterance (including inserted/prefixed/clipped replay words).
                s._replay_matched_end_ms = p_end
                s.pre_drop_ms = p_end
        if has_words:
            self._verbal_partial_seen = True
            s_cur = self.stream
            if s_cur is not None:
                p_st = getattr(s_cur, "_partial_start_ms", None)
                p_et = int(getattr(s_cur, "_partial_end_ms", 0) or 0)
                cur_sq: int | None = None
                if (p_st is not None or p_et > 0) and hasattr(s_cur, "seq_at_ms"):
                    cur_sq = s_cur.seq_at_ms(p_st, p_et or None, ignore_marks=True)
                if cur_sq is None:
                    nz_now = [sq for _, sq in getattr(s_cur, "_seq_spans", ()) if sq > 0]
                    if nz_now:
                        cur_sq = nz_now[-1]
                seen: list[dict] | None = getattr(s_cur, "_seen_verbal_partials", None)
                if seen is None:
                    seen = []
                    s_cur._seen_verbal_partials = seen
                cur_w = _words(text)
                in_untimed_batch = bool(getattr(s_cur, "_in_multi_live_batch_with_first", False))
                cur_bid = int(getattr(s_cur, "_cur_live_batch_id", 0) or 0)
                merged = False
                # 1. Exact-word upgrade of an earlier untimed partial when its timing is revealed
                #    (unless that untimed partial remains an explicit peer in the same live batch).
                if (p_st is not None or p_et > 0) and not in_untimed_batch:
                    for e in seen:
                        if cur_bid > 0 and e.get("bid") == cur_bid:
                            continue
                        if e["st"] is None and e["et"] == 0 and _words(e["text"]) == cur_w:
                            e["text"] = text
                            e["st"] = p_st
                            e["et"] = p_et
                            if cur_sq is not None:
                                e["sq"] = cur_sq
                            if cur_bid > 0:
                                e["bid"] = cur_bid
                            merged = True
                            break
                # 2. Same-interval timed growth/refinement (never merging peers co-listed in the
                #    same live batch, disjoint/touching peers, or an open-ended partial with a
                #    distant later utterance).
                if not merged and (p_st is not None or p_et > 0):
                    for e in seen:
                        if e["st"] is None and e["et"] == 0:
                            continue
                        if cur_bid > 0 and e.get("bid") == cur_bid:
                            continue
                        same_exact = e["st"] == p_st and e["et"] == p_et
                        same_seq = e["sq"] == cur_sq or e["sq"] is None or cur_sq is None
                        disjoint = (
                            (p_et > 0 and e["st"] is not None and p_et <= e["st"])
                            or (e["et"] > 0 and p_st is not None and e["et"] <= p_st)
                        )
                        both_bounded = e["et"] > 0 and p_et > 0
                        same_start = (
                            same_seq
                            and not disjoint
                            and e["st"] is not None
                            and p_st is not None
                            and (both_bounded or abs(p_st - e["st"]) <= 300)
                        )
                        endonly_refines = (
                            same_seq
                            and not disjoint
                            and e["st"] is None
                            and e["et"] > 0
                            and p_st is not None
                            and p_st < e["et"]
                            and p_et > 0
                        )
                        endonly_narrows = (
                            same_seq
                            and not disjoint
                            and p_st is None
                            and p_et > 0
                            and e["et"] > 0
                            and p_et <= e["et"]
                            and (e["st"] is None or e["st"] < p_et)
                        )
                        ew = _words(e["text"])
                        same_utt = (
                            _related_replay_utterance(e["text"], text)
                            if (both_bounded or endonly_narrows)
                            else _same_utterance_text(e["text"], text)
                        )
                        if (
                            (same_exact or same_start or endonly_refines or endonly_narrows)
                            and (len(cur_w) >= len(ew) or (p_et > 0 and e["et"] > 0 and p_et < e["et"]))
                            and same_utt
                        ):
                            e["text"] = text
                            if p_st is not None:
                                e["st"] = p_st
                            if p_et > 0:
                                e["et"] = p_et
                            if e["sq"] is None and cur_sq is not None:
                                e["sq"] = cur_sq
                            if cur_bid > 0:
                                e["bid"] = cur_bid
                            merged = True
                            break
                # 3. Prefix growth of an earlier untimed partial on the same capture sequence.
                if not merged and not in_untimed_batch:
                    for e in seen:
                        if cur_bid > 0 and e.get("bid") == cur_bid:
                            continue
                        same_seq = e["sq"] == cur_sq or e["sq"] is None or cur_sq is None
                        if (
                            e["st"] is None
                            and e["et"] == 0
                            and same_seq
                            and len(cur_w) >= len(_words(e["text"]))
                            and _same_utterance_text(e["text"], text)
                        ):
                            e["text"] = text
                            if p_st is not None:
                                e["st"] = p_st
                            if p_et > 0:
                                e["et"] = p_et
                            if (p_st is not None or p_et > 0) and cur_sq is not None:
                                e["sq"] = cur_sq
                            if cur_bid > 0:
                                e["bid"] = cur_bid
                            merged = True
                            break
                # 4. Exact-word untimed repeat of an existing entry on the same capture sequence.
                if not merged and p_st is None and p_et == 0:
                    for e in seen:
                        if cur_bid > 0 and e.get("bid") == cur_bid:
                            continue
                        if _words(e["text"]) == cur_w and (e["sq"] == cur_sq or e["sq"] is None or cur_sq is None):
                            if cur_bid > 0:
                                e["bid"] = cur_bid
                            merged = True
                            break
                if not merged:
                    seen.append({"text": text, "sq": cur_sq, "st": p_st, "et": p_et, "ord": len(seen), "bid": cur_bid})

                def _earlier_partial(a: dict, b: dict) -> bool:
                    a_timed = a["st"] is not None or a["et"] > 0
                    b_timed = b["st"] is not None or b["et"] > 0
                    if a_timed and b_timed:
                        a_key = (
                            a["et"] if a["st"] is None else a["st"],
                            0 if a["st"] is None else 1,
                            a["et"] if a["et"] > 0 else 10**9,
                            a["sq"] if a["sq"] is not None else -1,
                            a["ord"],
                        )
                        b_key = (
                            b["et"] if b["st"] is None else b["st"],
                            0 if b["st"] is None else 1,
                            b["et"] if b["et"] > 0 else 10**9,
                            b["sq"] if b["sq"] is not None else -1,
                            b["ord"],
                        )
                        return a_key < b_key
                    if a["sq"] is not None and b["sq"] is not None and a["sq"] != b["sq"]:
                        return a["sq"] < b["sq"]
                    return a["ord"] < b["ord"]

                best = seen[0]
                for cand in seen[1:]:
                    if _earlier_partial(cand, best):
                        best = cand
                s_cur._first_verbal_seq = best["sq"]
                s_cur._first_verbal_partial = best["text"]
                s_cur._first_verbal_start_ms = best["st"]
                s_cur._first_verbal_end_ms = best["et"]
                s_cur._first_verbal_ord = best["ord"]
        self._cancel_replay_timer()
        self._replay_until = 0.0
        if not self.talking:
            self.talking = True
            self.on_speech()
        self.on_partial(text)

    def _final(self, text: str) -> None:
        self.refusals = 0
        self._drops = 0
        has_words = bool(bare_alnum(text))
        if not has_words and (self._verbal_interrupted or self._verbal_partial_seen):
            # Nonverbal punctuation while verbal speech is unresolved (before or after drop)
            # MUST NOT clear the hold, cancel replay, or trigger ignore()/resume().
            self.last_final_at = asyncio.get_running_loop().time()
            return
        if has_words and self._verbal_interrupted:
            s = self.stream
            fin_start = getattr(s, "_last_final_start_ms", None) if s else None
            fin_end = getattr(s, "_last_final_end_ms", None) if s else None
            has_bound = bool(getattr(s, "has_pre_drop_bound", False)) if s else False
            bound_ms = int(getattr(s, "pre_drop_ms", 0) or 0) if has_bound else int(getattr(s, "replay_ms", 0) or 0) if s else 0
            cutoff = self._replay_cutoff_seq(pre_drop_only=True)
            spans = getattr(s, "_seq_spans", None) if s else None
            nz_spans = [sq for _, sq in (spans or ()) if sq > 0]
            latest_seq = nz_spans[-1] if nz_spans else None
            has_post_drop_speech = bool(latest_seq is not None and (cutoff is None or latest_seq > cutoff))
            pre_part = str(getattr(s, "pre_drop_partial", "") or "") if s else ""
            later_peers = tuple(getattr(s, "pre_drop_later_peers", ()) or ()) if s else ()
            is_later_peer = bool(
                later_peers
                and (
                    _is_later_peer_text(pre_part, later_peers, text)
                    or ((fin_end is None or fin_end > bound_ms) and (_words(text) != _words(pre_part) or any(_words(lp) == _words(pre_part) for lp in later_peers)))
                )
            )
            voiced_post_end = (
                s._voiced_end_after_ms(bound_ms)
                if (s is not None and (has_bound or bound_ms > 0) and hasattr(s, "_voiced_end_after_ms"))
                else 0
            )
            open_end_after_bound = bool(
                (has_bound or bound_ms > 0)
                and fin_end is None
                and voiced_post_end > bound_ms
                and (
                    (
                        fin_start is not None
                        and (voiced_post_end - bound_ms) > max(0, bound_ms - fin_start)
                        and (_words(text) != _words(pre_part) or fin_start >= bound_ms - 100 or is_later_peer)
                    )
                    or (
                        fin_start is None
                        and pre_part
                        and _words(text) != _words(pre_part)
                    )
                )
            )
            majority_after_bound = bool(
                (has_bound or bound_ms > 0)
                and fin_start is not None
                and fin_end is not None
                and fin_end > bound_ms
                and (fin_end - bound_ms) > max(0, bound_ms - fin_start)
            )
            matches_pre_drop = bool(
                fin_start is None
                and fin_end is None
                and pre_part
                and _same_utterance_text(pre_part, text)
                and not open_end_after_bound
                and not is_later_peer
                and not (s is not None and hasattr(s, "_has_post_drop_speech_burst") and s._has_post_drop_speech_burst())
            )
            lost_now = False
            if has_bound and bound_ms == 0:
                lost_now = True
            elif fin_start is not None and (has_bound or bound_ms > 0) and fin_start >= bound_ms:
                lost_now = True
            elif majority_after_bound or open_end_after_bound:
                lost_now = True
            elif (
                s is not None
                and (has_bound or bound_ms > 0)
                and pre_part
                and (
                    (is_later_peer and (fin_end is None or fin_end > bound_ms))
                    or (
                        (fin_end is None or fin_end > bound_ms)
                        and not getattr(s, "_pre_drop_exact_end", False)
                        and not _same_utterance_text(pre_part, text)
                    )
                )
            ):
                lost_now = True
            elif fin_start is None and not matches_pre_drop:
                if fin_end is not None and (has_bound or bound_ms > 0) and fin_end > bound_ms:
                    lost_now = True
                elif has_post_drop_speech:
                    lost_now = True
            if lost_now:
                # Fresh or untimed post-drop verbal final cannot prove resolution of the
                # interrupted pre-drop speech: declare pre-drop speech lost BEFORE delivering
                # this utterance so unrelated BACKGROUND/SIDE_TALK NEVER releases old work!
                self._cancel_replay_timer()
                self._verbal_interrupted = False
                self._verbal_partial_seen = False
                self._had_replay = False
                self._replay_until = 0.0
                self.talking = False
                if s is not None:
                    s.has_pre_drop_bound = False
                    s.pre_drop_later_peers = ()
                    s._lost_cutoff_seq = max(int(getattr(s, "_lost_cutoff_seq", 0) or 0), int(cutoff or 0))
                    s._lost_cutoff_ms = max(int(getattr(s, "_lost_cutoff_ms", 0) or 0), int(bound_ms or 0))
                    s._first_verbal_seq = None
                    s._first_verbal_partial = ""
                    s._first_verbal_start_ms = None
                    s._first_verbal_end_ms = 0
                    if hasattr(s, "_seen_verbal_partials"):
                        s._seen_verbal_partials.clear()
                self._emit_speech_lost(cutoff)
        earlier_disjoint_pre_bound = bool(
            self._verbal_interrupted
            and self.stream is not None
            and getattr(self.stream, "has_pre_drop_bound", False)
            and int(getattr(self.stream, "pre_drop_ms", 0) or 0) > 0
            and getattr(self.stream, "_last_final_end_ms", None) is not None
            and int(getattr(self.stream, "_last_final_end_ms", 0) or 0) <= int(getattr(self.stream, "pre_drop_ms", 0) or 0) - 100
            and hasattr(self.stream, "_voiced_end_after_ms")
            and self.stream._voiced_end_after_ms(int(getattr(self.stream, "_last_final_end_ms", 0) or 0))
            > int(getattr(self.stream, "_last_final_end_ms", 0) or 0)
            and str(getattr(self.stream, "pre_drop_partial", "") or "")
            and not _same_utterance_text(str(getattr(self.stream, "pre_drop_partial", "") or ""), text)
            and not _is_word_sublist(_words(str(getattr(self.stream, "pre_drop_partial", "") or "")), _words(text))
        )
        still_has_verbal = bool(
            self.stream
            and (
                bare_alnum(getattr(self.stream, "partial", ""))
                or earlier_disjoint_pre_bound
                or (
                    getattr(self.stream, "_last_final_was_earlier_rev", False)
                    and (self._verbal_partial_seen or self._verbal_interrupted)
                )
            )
        )
        if not still_has_verbal:
            self._cancel_replay_timer()
        if not self.talking:
            self.on_speech()
        if not still_has_verbal:
            self.talking = False
            if has_words:
                self._verbal_interrupted = False
                self._verbal_partial_seen = False
                if self.stream is not None:
                    self.stream.has_pre_drop_bound = False
                    self.stream.pre_drop_later_peers = ()
                    self.stream._first_verbal_seq = None
                    self.stream._first_verbal_partial = ""
                    self.stream._first_verbal_start_ms = None
                    self.stream._first_verbal_end_ms = 0
                    if hasattr(self.stream, "_seen_verbal_partials"):
                        self.stream._seen_verbal_partials.clear()
            self._had_replay = False
            self._replay_until = 0.0
        self.last_final_at = asyncio.get_running_loop().time()
        self.on_final(text)

    def _since(self, ended_ms: int) -> bytes:
        start = ended_ms * self.BYTES_PER_MS - (self.fed - len(self.sound))
        return bytes(self.sound[start:]) if ended_ms > 0 and 0 <= start < len(self.sound) else b""

    def _since_with_spans_bytes(self, ended_bytes: int) -> tuple[bytes, list[tuple[int, int]], int]:
        base = self.fed - len(self.sound)
        if ended_bytes > 0:
            rel = ended_bytes - base
            if not (0 <= rel < len(self.sound)):
                return b"", [], self.fed
            abs_start = base + rel
            return bytes(self.sound[rel:]), _slice_spans(self._sound_spans, abs_start, self.fed), abs_start
        rel = max(0, len(self.sound) - self.REPLAY_MAX_BYTES)
        abs_start = base + rel
        return bytes(self.sound[rel:]), _slice_spans(self._sound_spans, abs_start, self.fed), abs_start

    def _since_with_spans(self, ended_ms: int) -> tuple[bytes, list[tuple[int, int]]]:
        buf, spans, _ = self._since_with_spans_bytes(ended_ms * self.BYTES_PER_MS if ended_ms > 0 else 0)
        return buf, spans

    def _feed_spans(self, pcm: bytes, spans: list[tuple[int, int]]) -> None:
        off0 = self.fed
        for rel, sq in spans:
            if (sq > 0 or self._sound_spans) and (not self._sound_spans or self._sound_spans[-1][1] != sq):
                self._sound_spans.append((off0 + rel, sq))
        self.sound += pcm
        self.fed += len(pcm)
        if len(self.sound) > 2 * self.KEPT:
            del self.sound[: -self.KEPT]
            base = self.fed - len(self.sound)
            self._sound_spans = [(base + off, sq) for off, sq in _slice_spans(self._sound_spans, base, self.fed)]
        if hasattr(self.stream, "_seq_spans"):
            s_off0 = getattr(self.stream, "_fed_bytes", 0)
            for rel, sq in spans:
                if (sq > 0 or self.stream._seq_spans) and (not self.stream._seq_spans or self.stream._seq_spans[-1][1] != sq):
                    self.stream._seq_spans.append((s_off0 + rel, sq))
            self.stream._fed_bytes = s_off0 + len(pcm)
        self.stream.feed(pcm)

    def _feed(self, pcm: bytes, seq: int = 0) -> None:
        spans = [(0, seq)] if (seq > 0 or self._sound_spans or (self.stream is not None and getattr(self.stream, "_seq_spans", None))) else []
        self._feed_spans(pcm, spans)

    def feed(self, pcm: bytes, *, seq: int = 0) -> None:
        if self.closed:
            return
        if self._reconnecting or self.stream is None:
            # Buffer audio spoken across brief reconnects with its exact capture sequence!
            if (seq > 0 or self._drop_spans) and (not self._drop_spans or self._drop_spans[-1][1] != seq):
                self._drop_spans.append((len(self._drop_buf), seq))
            self._drop_buf += pcm
            if len(self._drop_buf) > self.REPLAY_MAX_BYTES:
                cut = len(self._drop_buf) - self.REPLAY_MAX_BYTES
                self._drop_spans = _slice_spans(self._drop_spans, cut, len(self._drop_buf))
                self._drop_marks = [(max(0, off - cut), sq) for off, sq in self._drop_marks]
                self._pre_drop_bytes = max(0, self._pre_drop_bytes - cut)
                del self._drop_buf[:cut]
            return
        now = asyncio.get_running_loop().time()
        if not self.talking and now - self.started > self.MAX_SESSION_S:
            self._new()
        elif (
            not self.talking
            and now - self.started > self.CORPUS_REFRESH_S
            and now - self.last_final_at > 2.5
        ):
            corp = self.corpus()
            fp = json.dumps(corp, sort_keys=True, ensure_ascii=False) if corp else ""
            if fp != self._corpus_fp:
                self._new()
        self._feed(pcm, seq=seq)

    def reset_stream(self) -> None:
        """Rotate to a fresh ASR stream so pre-halt audio can never finalize late."""
        if self.closed:
            return
        self._cancel_replay_timer()
        self._drop_buf.clear()
        self._drop_spans.clear()
        self._drop_marks.clear()
        self._pre_drop_bytes = 0
        self._has_pre_drop_bound = False
        self._pre_drop_exact_end = False
        self._pre_drop_seq = None
        self._pre_drop_partial = ""
        self.talking = False
        self._reconnecting = False
        self._pending_replay = False
        self._had_replay = False
        self._verbal_partial_seen = False
        self._verbal_interrupted = False
        self._replay_until = 0.0
        self._new()

    def stop(self) -> None:
        self.closed = True
        self._cancel_replay_timer()
        self._drop_buf.clear()
        self._drop_spans.clear()
        self._drop_marks.clear()
        self._pre_drop_bytes = 0
        self._has_pre_drop_bound = False
        self._pre_drop_exact_end = False
        self._pre_drop_seq = None
        self._pre_drop_partial = ""
        self.talking = False
        self._reconnecting = False
        self._pending_replay = False
        self._had_replay = False
        self._verbal_partial_seen = False
        self._verbal_interrupted = False
        self._replay_until = 0.0
        if self.stream:
            self.stream.end()
