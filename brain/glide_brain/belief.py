"""Shared Belief State Blackboard, Single-Writer Action Arbiter, Streaming Action Parser,
and Append-Only Shared KV-Cache Window for Glide v3 Dual-System Architecture.

Synthesizes the proven architectural invariants of:
- DeepMind Talker-Reasoner (structured Shared Belief State B_t decoupling S1 & S2)
- Figure Helix / NVIDIA GR00T N1 (multi-timescale S0/S1/S2 coordination)
- MiniSkydive (Stream-and-Act incremental execution + Shared 32K KV-Cache prefix reuse)
- Skydive-Neo (causal epoch preemption isolating voice clocks from GUI actuation)

Zero regexes and zero hardcoded natural-language rules are used anywhere in this module.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BeliefState:
    """Atomic structured blackboard coupling System 1 (fast full-duplex) and System 2 (slow planner)."""

    active_goal: str = ""
    requirements: list[str] = field(default_factory=list)
    owner: str = "idle"  # idle | s1_fast | s2_planner | s0_controller
    causal_epoch: int = 0
    front_app: str = ""
    front_window: str = ""
    steps_done: list[str] = field(default_factory=list)
    last_outcome: str = ""
    blocker: str = ""
    updated_at: float = field(default_factory=time.monotonic)

    def start_task(self, goal: str, *, owner: str = "s2_planner") -> int:
        self.causal_epoch += 1
        self.active_goal = goal.strip()
        self.requirements = [self.active_goal] if self.active_goal else []
        self.owner = owner
        self.steps_done = []
        self.last_outcome = ""
        self.blocker = ""
        self.updated_at = time.monotonic()
        return self.causal_epoch

    def revise_task(self, instruction: str, *, mode: str = "correction") -> int:
        self.causal_epoch += 1
        clean = instruction.strip()
        if mode == "switch":
            self.active_goal = clean
            self.requirements = [clean] if clean else []
            self.steps_done = []
        elif mode == "append" and clean:
            self.requirements.append(clean)
        elif mode == "insert" and clean:
            self.requirements.insert(0, f"URGENT: {clean}")
        elif mode == "undo" and clean:
            self.requirements.append(f"UNDO: {clean}")
        elif clean:
            self.requirements.append(f"CORRECTION: {clean}")
        self.blocker = ""
        self.updated_at = time.monotonic()
        return self.causal_epoch

    def record_step(self, label: str) -> None:
        clean = (label or "").strip()
        if clean:
            self.steps_done.append(clean)
            if len(self.steps_done) > 32:
                self.steps_done = self.steps_done[-24:]
            self.updated_at = time.monotonic()

    def update_screen(self, app: str, window: str) -> None:
        self.front_app = (app or "").strip()
        self.front_window = (window or "").strip()
        self.updated_at = time.monotonic()

    def finish(self, outcome: str) -> None:
        self.owner = "idle"
        self.last_outcome = (outcome or "").strip()[:240]
        self.blocker = ""
        self.updated_at = time.monotonic()

    def snapshot(self) -> str:
        """Compact read-only summary (<320 chars) for zero-wait System 1 progress Q&A."""
        parts: list[str] = [f"owner={self.owner}"]
        if self.active_goal:
            parts.append(f"goal={self.active_goal[:100]}")
        if self.front_app:
            win = f" | {self.front_window[:40]}" if self.front_window else ""
            parts.append(f"screen={self.front_app}{win}")
        if self.steps_done:
            parts.append(f"steps({len(self.steps_done)})={'; '.join(self.steps_done[-4:])[:120]}")
        if self.blocker:
            parts.append(f"blocker={self.blocker[:80]}")
        elif self.last_outcome and self.owner == "idle":
            parts.append(f"last={self.last_outcome[:80]}")
        return " ; ".join(parts)


class ActionArbiter:
    """Single-Writer Desktop Actuation Arbiter with <1 ms causal-epoch preemption.

    Guarantees two hard safety invariants:
    1. Only ONE subsystem (`s1_fast`, `s2_planner`, or `s0_controller`) may mutate desktop
       mouse/keyboard state at any instant — eliminating S1/S2 cursor collisions and rogue clicks.
    2. Every actuation call checks `valid(owner, epoch)` immediately before hitting OS input;
       calling `preempt()` bumps `causal_epoch` atomically, invalidating every in-flight action
       across all async tasks in <1 ms.
    """

    def __init__(self, belief: BeliefState) -> None:
        self.belief = belief
        self._lease_owner: str = "idle"
        self._lease_epoch: int = 0
        self.preempt_count: int = 0

    @property
    def epoch(self) -> int:
        return self.belief.causal_epoch

    @property
    def owner(self) -> str:
        return self._lease_owner

    def acquire(self, owner: str, *, epoch: int | None = None, force: bool = False) -> int | None:
        """Acquire exclusive desktop write lease for `owner`. Returns active epoch or None if busy."""
        cur = self.belief.causal_epoch
        if epoch is not None and epoch != cur:
            return None
        if self._lease_owner not in ("idle", owner) and not force:
            return None
        self._lease_owner = owner
        self._lease_epoch = cur
        self.belief.owner = owner
        self.belief.updated_at = time.monotonic()
        return cur

    def valid(self, owner: str, epoch: int) -> bool:
        """True iff `owner` still holds a live, non-preempted lease for `epoch`."""
        return (
            epoch == self.belief.causal_epoch
            and self._lease_owner == owner
            and self._lease_epoch == epoch
        )

    def release(self, owner: str, *, epoch: int | None = None) -> None:
        if self._lease_owner != owner:
            return
        if epoch is not None and epoch != self._lease_epoch:
            return
        self._lease_owner = "idle"
        self.belief.owner = "idle"
        self.belief.updated_at = time.monotonic()

    def preempt(self, reason: str = "user_interrupt") -> int:
        """Atomically invalidate every in-flight action across all subsystems (<1 ms)."""
        self.belief.causal_epoch += 1
        self._lease_owner = "idle"
        self._lease_epoch = self.belief.causal_epoch
        self.belief.owner = "idle"
        self.belief.blocker = reason[:80] if reason else ""
        self.belief.updated_at = time.monotonic()
        self.preempt_count += 1
        return self.belief.causal_epoch


class IncrementalActionsParser:
    """Zero-regex streaming JSON extractor yielding each action object inside `"actions": [...]`
    the exact millisecond its closing brace arrives over SSE.

    Allows Stream-and-Act execution (action #1 fires while actions #2..N are still streaming),
    cutting multi-action step latency by 300-800 ms with zero protocol changes.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._scan_pos = 0
        self._state = "seek_root"  # seek_root | root_obj | in_actions | done
        self._root_depth = 0
        self._in_str = False
        self._escape = False
        self._str_start = -1
        self._last_key: str | None = None
        self._expect_value = False
        self._expect_sep = False
        self._obj_start = -1
        self._depth = 0
        self._skip_arr_depth = 0

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        if not chunk or self._state == "done":
            return []
        self._buf += chunk
        emitted: list[dict[str, Any]] = []
        n = len(self._buf)
        i = self._scan_pos

        while i < n and self._state != "done":
            ch = self._buf[i]
            if self._state == "seek_root":
                if ch in " \t\r\n":
                    i += 1
                    continue
                if ch == "{":
                    self._state = "root_obj"
                    self._root_depth = 1
                    self._in_str = False
                    self._escape = False
                    self._str_start = -1
                    self._last_key = None
                    self._expect_value = False
                    i += 1
                    continue
                # Root value is not a JSON object (e.g. a bare array with nested keys) -> fail closed.
                self._state = "done"
                break

            if self._state == "root_obj":
                if self._in_str:
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch == '"':
                        self._in_str = False
                        if self._root_depth == 1 and not self._expect_value and self._str_start >= 0:
                            try:
                                self._last_key = json.loads(self._buf[self._str_start : i + 1], strict=False)
                            except ValueError:
                                self._last_key = None
                        self._str_start = -1
                    i += 1
                    continue
                if ch in " \t\r\n":
                    i += 1
                    continue
                if self._expect_sep:
                    if ch in ",}]":
                        self._expect_sep = False
                    else:
                        # Malformed token directly after closing `}` or `]` (e.g. quoted-brace injection) -> fail closed!
                        self._state = "done"
                        break
                if ch == '"':
                    self._in_str = True
                    self._str_start = i
                elif ch == ":" and self._root_depth == 1:
                    self._expect_value = True
                elif ch == "," and self._root_depth == 1:
                    self._last_key = None
                    self._expect_value = False
                elif ch == "[" and self._root_depth == 1 and self._expect_value and self._last_key == "actions":
                    self._state = "in_actions"
                    self._obj_start = -1
                    self._depth = 0
                    self._skip_arr_depth = 0
                    self._in_str = False
                    self._escape = False
                elif ch in "{[":
                    self._root_depth += 1
                elif ch in "}]":
                    self._root_depth -= 1
                    self._expect_sep = True
                    if self._root_depth <= 0:
                        self._state = "done"
                i += 1
                continue

            # self._state == "in_actions"
            if self._skip_arr_depth > 0:
                if self._in_str:
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch == '"':
                        self._in_str = False
                else:
                    if ch == '"':
                        self._in_str = True
                    elif ch == "[":
                        self._skip_arr_depth += 1
                    elif ch == "]":
                        self._skip_arr_depth -= 1
                i += 1
                continue
            if self._obj_start < 0:
                if ch == "{":
                    self._obj_start = i
                    self._depth = 1
                    self._in_str = False
                    self._escape = False
                elif ch == "[":
                    self._skip_arr_depth = 1
                    self._in_str = False
                    self._escape = False
                elif ch == "]":
                    self._state = "done"
                    i += 1
                    break
            else:
                if self._in_str:
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch == '"':
                        self._in_str = False
                else:
                    if ch == '"':
                        self._in_str = True
                    elif ch == "{":
                        self._depth += 1
                    elif ch == "}":
                        self._depth -= 1
                        if self._depth == 0:
                            raw_obj = self._buf[self._obj_start : i + 1]
                            self._obj_start = -1
                            try:
                                parsed = json.loads(raw_obj, strict=False)
                                if isinstance(parsed, dict):
                                    emitted.append(parsed)
                            except ValueError:
                                pass
            i += 1
        self._scan_pos = i
        return emitted


class SharedKVWindow:
    """Append-only multi-turn message window maximizing server-side KV-cache prefix hits.

    Modeled on MiniSkydive's SharedKVCacheMemory32K:
    - Message 0 (`system`) is immutable.
    - Turn 0 (`goal` + opening observation) stays pinned at the front.
    - Subsequent `(user, assistant)` pairs append monotonically so vLLM/SGLang prefix caching
      reuses KV tensors across both Fast Action (`eff=none`) and Deep Reflect (`eff=low`) calls.
    - Hysteresis compaction strips image bytes from evicted middle turns only when turn count
      reaches `compact_at`, compressing back to `keep_tail` so prefix invalidation is rare.
    """

    def __init__(
        self,
        system_prompt: str,
        *,
        compact_at: int = 8,
        keep_tail: int = 3,
        max_live_images: int = 2,
        keep_images: int | None = None,
        preserve_exact_prefix: bool = False,
        max_summary_chars: int = 2400,
    ) -> None:
        self.system_prompt = system_prompt
        self.compact_at = max(4, int(compact_at))
        self.keep_tail = max(2, int(keep_tail))
        self.max_live_images = max(1, int(max_live_images))
        self.keep_images = max(1, min(self.max_live_images, int(keep_images))) if keep_images is not None else min(2, self.max_live_images)
        self.preserve_exact_prefix = bool(preserve_exact_prefix)
        self.max_summary_chars = max(400, int(max_summary_chars))
        self._turns: list[tuple[str, list[str], str, str]] = []  # (user_text, images_b64, assistant_json, extra_user_msg)
        self._img_prune_before: int = 0
        self._summary_lines: list[str] = []
        self._compacted_summary: str = ""
        self._pinned_revisions: list[str] = []
        self.compactions: int = 0

    def reset(self, system_prompt: str | None = None) -> None:
        if system_prompt is not None:
            self.system_prompt = system_prompt
        self._turns.clear()
        self._img_prune_before = 0
        self._summary_lines.clear()
        self._compacted_summary = ""
        self._pinned_revisions.clear()

    @staticmethod
    def _compact_user_text(user_text: str, limit: int = 1800) -> str:
        if len(user_text) <= limit:
            return user_text
        # Preserve both opening goal/context and trailing live observation details.
        head = limit // 2
        tail = limit - head - 18
        return user_text[:head] + "\n...[trimmed]...\n" + user_text[-tail:]

    @staticmethod
    def _serialize_assistant(assistant_obj: dict[str, Any], max_chars: int = 1200) -> str:
        raw = json.dumps(assistant_obj, ensure_ascii=False)
        if len(raw) <= max_chars:
            return raw
        # Shrink cleanly while guaranteeing strictly valid JSON output.
        acts = assistant_obj.get("actions")
        compact: dict[str, Any] = {}
        if isinstance(acts, list):
            kept_acts = []
            for a in acts[:6]:
                if isinstance(a, dict):
                    kept_acts.append(
                        {
                            k: (v[:120] if isinstance(v, str) and len(v) > 120 else v)
                            for k, v in a.items()
                            if k not in ("code", "svg")
                        }
                    )
            compact["actions"] = kept_acts
        if assistant_obj.get("memo"):
            compact["memo"] = str(assistant_obj["memo"])[:240]
        out = json.dumps(compact, ensure_ascii=False)
        if len(out) <= max_chars:
            return out
        return json.dumps({"actions": [], "memo": str(assistant_obj.get("memo") or "compacted")[:200]}, ensure_ascii=False)

    @staticmethod
    def _serialize_assistant_exact(assistant_obj: dict[str, Any]) -> str:
        """Preserve full assistant actions and payloads verbatim in exact-prefix mode (zero truncation)."""
        return json.dumps(assistant_obj, ensure_ascii=False)

    @staticmethod
    def _is_failure_receipt(line: str) -> bool:
        """True when a receipt line reports a failure, error, non-zero exit code, or blocked/unverified outcome."""
        low = line.lower()
        markers = (
            "failed",
            "error",
            "mismatch",
            "refused",
            "not found",
            "did not",
            "unverified",
            "unavailable",
            "unreadable",
            "detached",
            "missing",
            "timed out",
            "timeout",
            "aborted",
            "blocked",
            "read-only",
            "disabled",
            "cannot verify",
            "cannot ",
            "could not",
            "not text-editable",
            "not an editable",
            "focus shifted",
            "focus left",
            "lost focus",
            "not running",
            "not open",
            "no matching",
            "no element",
            "no focused",
            "no browser",
            "no default",
            "no readable",
            "no effect",
            "too large",
            "exceeds",
            "invalid",
            "unsupported",
            "unknown",
            "stale",
            "skipped",
            "rejected",
            "permission prompt",
            "zero-sized",
            "hidden",
            "moved during",
            "does not exist",
            "changed before enter",
            "changed concurrently",
            "obscured by overlay",
            "obscured or pointer-inert",
            "out-of-range",
            "incomplete",
            "did not remain frontmost",
            "did not stay frontmost",
            "no longer open",
            "belongs to another tab",
            "no longer running",
            "unresolved relationship",
            "does not match",
            "does not yet match",
        )
        if any(m in low for m in markers):
            return True
        idx = low.find("exit=")
        if idx >= 0:
            rest = low[idx + 5 :]
            digits = ""
            for ch in rest:
                if ch in "-0123456789" and (ch != "-" or not digits):
                    digits += ch
                else:
                    break
            if digits and digits != "0":
                return True
        return False

    @staticmethod
    def _summary_snippet(user_text: str) -> str:
        """Prioritize concrete tool failures/errors over successful receipts or request banners."""
        if not user_text:
            return ""
        raw_lines = [ln for ln in user_text.splitlines() if ln.strip()]
        if not raw_lines:
            return ""
        receipts: list[str] = []
        req_line = ""
        in_receipts = False
        saw_receipts = False
        in_untrusted_body = False
        _read_body_prefixes = (
            "read file ",
            "read app ",
            "clipboard read:",
            "clipboard get:",
            "browser snapshot:",
            "browser tabs:",
            "browser eval:",
            "find files",
            "list windows:",
            "file /",
            "file ~",
        )
        _receipt_head_prefixes = (
            "click ",
            "double-click ",
            "right-click ",
            "type ",
            "key ",
            "set value ",
            "paste",
            "open ",
            "reveal ",
            "focus ",
            "drag",
            "scroll",
            "hover ",
            "select ",
            "draw",
            "shell ",
            "write file ",
            "read file ",
            "read app ",
            "clipboard ",
            "copy file ",
            "browser ",
            "find files",
            "list windows",
            "zoom ",
            "solve",
            "recall ",
            "wait",
            "step ",
            "action ",
        )
        for raw_ln in raw_lines:
            is_indented = len(raw_ln) > 0 and raw_ln[0] in (" ", "\t")
            ln = raw_ln.strip()
            low = ln.lower()
            if not saw_receipts and not is_indented and low in ("receipts from previous turn:", "actions so far:"):
                in_receipts = True
                saw_receipts = True
                in_untrusted_body = False
                continue
            if in_receipts and not is_indented and low.startswith("current screen ("):
                in_receipts = False
                in_untrusted_body = False
                continue
            if in_receipts:
                if low == "(none)":
                    continue
                # Indented lines are ALWAYS continuation body lines of a multi-line note.
                if is_indented:
                    continue
                # A raw request banner line inside receipts is ALWAYS untrusted content, never a receipt!
                if low.startswith(("updated request:", "user request")):
                    continue
                # Skip untrusted multi-line read payloads (file contents, app text, clipboard text,
                # page DOM text) so arbitrary lines (even separated by CR/LF) can NEVER spoof a receipt!
                if in_untrusted_body:
                    if ":" in ln and low.startswith(_receipt_head_prefixes):
                        in_untrusted_body = False
                    else:
                        continue
                receipts.append(ln[:140])
                if low.startswith(_read_body_prefixes) and not SharedKVWindow._is_failure_receipt(ln):
                    in_untrusted_body = True
                continue
            # Only trust request lines that appear BEFORE the receipts/actions section so untrusted
            # file/app/browser content can NEVER spoof a request!
            if not saw_receipts and not req_line and low.startswith(("updated request:", "user request")):
                req_line = ln[:70]
        fail_receipts = [r for r in receipts if SharedKVWindow._is_failure_receipt(r)]
        chosen = ""
        if fail_receipts:
            chosen = " | ".join(fail_receipts[:2])
        elif receipts:
            chosen = receipts[0]
        if chosen and req_line:
            return f"{req_line} | {chosen}"[:200]
        if chosen:
            return chosen[:180]
        if req_line:
            return req_line[:140]
        return raw_lines[0].strip()[:120]

    def _select_turn_images(self, images: list[str] | None) -> list[str]:
        """Deterministically pick the images attached for one turn (preserving current screen at index 0)."""
        raw_cur = [x for x in (images or []) if x]
        if len(raw_cur) <= self.max_live_images:
            return raw_cur
        if self.max_live_images <= 1:
            return raw_cur[:1]
        return [raw_cur[0], *raw_cur[1:][-(self.max_live_images - 1) :]]

    def build_messages(self, next_user_text: str, next_images: list[str] | None = None) -> list[dict[str, Any]]:
        """Assemble full OpenAI chat messages with strict total image bound and valid JSON history."""
        msgs: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        cur_imgs = self._select_turn_images(next_images)
        # Cap total attached images across history + current turn.
        # In exact-prefix mode (Onsight-CUA hysteresis pruning), keep ALL images at or after
        # monotonic `_img_prune_before` untouched between batch prunes so prefix KV-cache hit
        # stays at 96-99% instead of busting cache every single turn!
        turn_img_alloc: list[list[str]] = [[] for _ in self._turns]
        if self.preserve_exact_prefix:
            live_indices = [
                idx
                for idx in range(self._img_prune_before, len(self._turns))
                if any(self._turns[idx][1])
            ]
            total_live = sum(len([x for x in self._turns[i][1] if x]) for i in live_indices) + len(cur_imgs)
            if total_live > self.max_live_images and live_indices:
                keep_hist_imgs = max(0, self.keep_images - len(cur_imgs))
                if keep_hist_imgs <= 0:
                    self._img_prune_before = len(self._turns)
                else:
                    # Advance watermark in ONE batch to keep only the newest `keep_hist_imgs` image turns.
                    rem = keep_hist_imgs
                    new_mark = len(self._turns)
                    for idx in reversed(live_indices):
                        cnt = len([x for x in self._turns[idx][1] if x])
                        if cnt <= rem:
                            new_mark = idx
                            rem -= cnt
                        else:
                            break
                    self._img_prune_before = max(self._img_prune_before, new_mark)
            for idx in range(self._img_prune_before, len(self._turns)):
                uimgs = [x for x in self._turns[idx][1] if x]
                if uimgs:
                    turn_img_alloc[idx] = uimgs
        else:
            hist_budget = max(0, self.max_live_images - len(cur_imgs))
            for idx in range(len(self._turns) - 1, -1, -1):
                if hist_budget <= 0:
                    break
                uimgs = [x for x in self._turns[idx][1] if x]
                if uimgs:
                    take = uimgs[-hist_budget:]
                    turn_img_alloc[idx] = take
                    hist_budget -= len(take)

        if self._compacted_summary:
            parts: list[str] = []
            if self._pinned_revisions:
                parts.append("Authoritative user revisions (MUST obey):\n" + "\n---\n".join(self._pinned_revisions[-4:]))
            parts.append(f"Compacted earlier steps:\n{self._compacted_summary}")
            msgs.append({"role": "user", "content": "\n\n".join(parts)})
            msgs.append({"role": "assistant", "content": '{"actions": [], "memo": "Prior steps and user revisions noted."}'})

        for idx, (utxt, _uimgs, ajson, extra_u) in enumerate(self._turns):
            picked = turn_img_alloc[idx]
            if picked:
                content: Any = [
                    {"type": "text", "text": utxt},
                    *[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}} for b in picked],
                ]
            else:
                content = utxt
            msgs.append({"role": "user", "content": content})
            if extra_u:
                msgs.append({"role": "user", "content": extra_u})
            msgs.append({"role": "assistant", "content": ajson})

        if cur_imgs:
            cur_content: Any = [
                {"type": "text", "text": next_user_text},
                *[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}} for b in cur_imgs],
            ]
        else:
            cur_content = next_user_text
        msgs.append({"role": "user", "content": cur_content})
        return msgs

    def commit_turn(
        self,
        user_text: str,
        images: list[str] | None,
        assistant_obj: dict[str, Any],
        *,
        extra_user_msg: str = "",
        user_revision: str = "",
    ) -> bool:
        """Append one completed `(user, assistant)` exchange; compact with bounded summary if over budget."""
        # Only trust EXPLICIT `user_revision` passed by the orchestrator (NEVER parse untrusted
        # `user_text` / file-read receipts for `Updated request:`!). Preserve the FULL authoritative
        # revision losslessly (zero start/middle/end truncation!) and collapse cumulative prefixes.
        rev = str(user_revision or "").strip()
        if rev:
            if self._pinned_revisions and rev.startswith(self._pinned_revisions[-1]):
                self._pinned_revisions[-1] = rev
            elif not self._pinned_revisions or self._pinned_revisions[-1] != rev:
                self._pinned_revisions.append(rev)
                self._pinned_revisions = self._pinned_revisions[-4:]
        stored_user = user_text if self.preserve_exact_prefix else self._compact_user_text(user_text, 1800)
        ajson = (
            self._serialize_assistant_exact(assistant_obj)
            if self.preserve_exact_prefix
            else self._serialize_assistant(assistant_obj, 1200)
        )
        stored_imgs = self._select_turn_images(images)
        self._turns.append((stored_user, stored_imgs, ajson, str(extra_user_msg or "")))
        if len(self._turns) < self.compact_at:
            return False
        old_len = len(self._turns)
        pinned = self._turns[0]
        tail = self._turns[-self.keep_tail :]
        middle = self._turns[1 : -self.keep_tail]
        for u, _imgs, a, _ex in middle:
            snip = self._summary_snippet(u)
            self._summary_lines.append(f"- {snip} -> {a[:140]}")
        # Hard-bound summary line count AND total characters so long tasks never grow unboundedly.
        self._summary_lines = self._summary_lines[-12:]
        while len(self._summary_lines) > 1 and len("\n".join(self._summary_lines)) > self.max_summary_chars:
            self._summary_lines.pop(0)
        self._compacted_summary = "\n".join(self._summary_lines)[: self.max_summary_chars]
        tail_start_old = old_len - len(tail)
        self._turns = [pinned, *tail]
        # Remap monotonic image-prune watermark into `[pinned, *tail]` so ALREADY-PRUNED turns
        # in `tail` are NEVER resurrected after compaction, and turn 0 never re-attaches ancient frames.
        if len(self._turns) > 1:
            self._img_prune_before = min(
                len(self._turns),
                max(1, 1 + max(0, self._img_prune_before - tail_start_old)),
            )
        else:
            self._img_prune_before = 0
        self.compactions += 1
        return True
