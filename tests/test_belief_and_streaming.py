"""Unit tests for Glide v3 Dual-System core: BeliefState, ActionArbiter,
IncrementalActionsParser (Stream-and-Act), and SharedKVWindow.
"""

from __future__ import annotations

import asyncio
import json
import unittest

from glide_brain.belief import (
    ActionArbiter,
    BeliefState,
    IncrementalActionsParser,
    SharedKVWindow,
)


class TestBeliefAndStreaming(unittest.TestCase):
    def test_belief_state_lifecycle_and_compact_snapshot(self) -> None:
        b = BeliefState()
        ep1 = b.start_task("Open Notes and draw a pig face", owner="s2_planner")
        self.assertEqual(ep1, 1)
        self.assertEqual(b.owner, "s2_planner")
        b.update_screen("Notes", "Quick Note")
        b.record_step("Open Notes")
        b.record_step("Draw head circle")
        snap = b.snapshot()
        self.assertIn("owner=s2_planner", snap)
        self.assertIn("Notes", snap)
        self.assertIn("steps(2)=", snap)
        ep2 = b.revise_task("make ears bigger", mode="append")
        self.assertEqual(ep2, 2)
        self.assertEqual(len(b.requirements), 2)
        b.finish("Pig face drawn in Notes.")
        self.assertEqual(b.owner, "idle")
        self.assertIn("last=Pig face drawn", b.snapshot())

    def test_action_arbiter_single_writer_and_causal_preemption(self) -> None:
        b = BeliefState()
        arb = ActionArbiter(b)
        ep = b.start_task("Edit spreadsheet", owner="s2_planner")
        self.assertEqual(arb.acquire("s2_planner", epoch=ep), ep)
        self.assertTrue(arb.valid("s2_planner", ep))
        # Single-writer mutual exclusion: S1 cannot grab cursor while S2 holds lease
        self.assertIsNone(arb.acquire("s1_fast"))
        # Preemption atomically bumps causal_epoch and invalidates S2 in <1 ms
        ep_new = arb.preempt("user_stop")
        self.assertGreater(ep_new, ep)
        self.assertFalse(arb.valid("s2_planner", ep))
        self.assertEqual(arb.owner, "idle")
        self.assertEqual(arb.preempt_count, 1)
        # S1 can now acquire cleanly on the new epoch
        self.assertEqual(arb.acquire("s1_fast", epoch=ep_new), ep_new)
        self.assertTrue(arb.valid("s1_fast", ep_new))
        arb.release("s1_fast", epoch=ep_new)
        self.assertEqual(arb.owner, "idle")

    def test_incremental_actions_parser_streams_brace_by_brace(self) -> None:
        p = IncrementalActionsParser()
        payload = json.dumps(
            {
                "memo": "Opening Notes and typing {escaped} \"quoted\" text",
                "actions": [
                    {"type": "open", "app": "Notes"},
                    {"type": "key", "combo": "cmd+n"},
                    {"type": "type", "text": "Hello {world} \"test\"!", "enter": True},
                    {"type": "done", "outcome": "acted", "say": "Done"},
                ],
            },
            ensure_ascii=False,
        )
        emitted: list[tuple[int, dict]] = []
        # Feed 5 characters at a time to simulate SSE token deltas
        for pos in range(0, len(payload), 5):
            chunk = payload[pos : pos + 5]
            for act in p.feed(chunk):
                emitted.append((pos, act))

        self.assertEqual(len(emitted), 4)
        self.assertEqual([a["type"] for _, a in emitted], ["open", "key", "type", "done"])
        self.assertEqual(emitted[2][1]["text"], 'Hello {world} "test"!')
        # Crucial Stream-and-Act property: action #0 emitted WELL BEFORE stream ended!
        self.assertLess(emitted[0][0], len(payload) // 2)

    def test_shared_kv_window_append_only_and_hysteresis_compaction(self) -> None:
        kv = SharedKVWindow("IMMUTABLE SYSTEM PROMPT", compact_at=5, keep_tail=2, max_live_images=2)
        for i in range(4):
            msgs = kv.build_messages(f"Turn {i} observation", [f"img_{i}"])
            self.assertEqual(msgs[0], {"role": "system", "content": "IMMUTABLE SYSTEM PROMPT"})
            compacted = kv.commit_turn(f"Turn {i} observation", [f"img_{i}"], {"actions": [{"type": "click", "x": i, "y": i}]})
            self.assertFalse(compacted)
        # 5th turn triggers hysteresis compaction (pins turn 0, folds middle, keeps tail)
        compacted = kv.commit_turn("Turn 4 observation", ["img_4"], {"actions": [{"type": "done", "say": "ok"}]})
        self.assertTrue(compacted)
        self.assertEqual(kv.compactions, 1)
        msgs = kv.build_messages("Turn 5 observation", ["img_5"])
        self.assertEqual(msgs[0]["content"], "IMMUTABLE SYSTEM PROMPT")
        # Only latest 2 images (turn 4 + current turn 5) remain as image_url payloads
        img_parts = sum(
            1
            for m in msgs
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        )
        self.assertEqual(img_parts, 2)

    def test_incremental_parser_ignores_nested_actions_key(self) -> None:
        p = IncrementalActionsParser()
        payload = json.dumps(
            {
                "rejected": {"actions": [{"type": "key", "combo": "cmd+t"}]},
                "actions": [{"type": "done", "outcome": "answered", "say": "OK"}],
            }
        )
        emitted: list[dict] = []
        for pos in range(0, len(payload), 7):
            emitted.extend(p.feed(payload[pos : pos + 7]))
        self.assertEqual(emitted, [{"type": "done", "outcome": "answered", "say": "OK"}])

    def test_shared_kv_window_bounds_summary_images_and_valid_json(self) -> None:
        kv = SharedKVWindow("SYS", compact_at=6, keep_tail=2, max_live_images=2, max_summary_chars=900)
        for i in range(45):
            long_user = f"Turn {i} header\n" + ("x" * 2000) + f"\nCurrent screen element #{i}"
            long_reply = {
                "actions": [{"type": "type", "text": "y" * 2000}],
                "memo": f"step-{i} " + ("z" * 400),
            }
            kv.commit_turn(long_user, [f"img_{i}_a", f"img_{i}_b"], long_reply)
        self.assertLessEqual(len(kv._compacted_summary), 900)
        msgs = kv.build_messages("Final turn", ["cur_a", "cur_b"])
        # Total attached images across all messages strictly bounded to max_live_images=2
        img_parts = sum(
            1
            for m in msgs
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        )
        self.assertEqual(img_parts, 2)
        # Every historical assistant message must remain strictly valid JSON
        for m in msgs:
            if m.get("role") == "assistant":
                parsed = json.loads(m["content"])
                self.assertIsInstance(parsed, dict)

    def test_llm_parse_json_wraps_bare_action_array(self) -> None:
        from glide_brain.llm import parse_json

        res = parse_json('[{"type": "wait", "ms": 4000}]')
        self.assertEqual(res, {"actions": [{"type": "wait", "ms": 4000}]})

    def test_controller_multidisplay_origin_mapping_and_box_clipping(self) -> None:
        import numpy as np
        from glide_brain.controller import VisionController
        from glide_brain.controller_worker import IO

        class _FakeHands:
            shared_frames_path = None

        class _FakeFront:
            hands = _FakeHands()

        ctrl = VisionController(_FakeFront(), "def control(io):\n    pass\n", "test")
        ctrl._origin_x = 1920.0
        ctrl._origin_y = 120.0
        ctrl._pt_per_px = 1.5
        self.assertEqual(ctrl._to_screen(100, 50), (2070.0, 195.0))

        class _FakeFrames:
            width = 100
            height = 80

            def latest(self):
                return (0, 0.0, None)

        io = IO(_FakeFrames())
        rgb = np.zeros((80, 100, 3), dtype=np.uint8)
        rgb[10:20, 90:100] = (255, 0, 0)
        # Out-of-bounds / far-right float box must never produce negative centroids or OpenCV errors
        blobs = io.color_blobs(rgb, (255, 0, 0), box=(85.4, 5.2, 120.9, 25.8))
        self.assertTrue(all(b["x"] >= 0 and b["y"] >= 0 for b in blobs))
        # Empty / collapsed box cleanly returns []
        self.assertEqual(io.color_blobs(rgb, (255, 0, 0), box=(50, 50, 50, 60)), [])
        self.assertEqual(io.hsv_blobs(rgb, (0, 0, 0), (179, 255, 255), box=(110, 10, 120, 20)), [])

    def test_minicpm_manual_takeover_and_same_breath_stop(self) -> None:
        from glide_brain import config
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        async def _run() -> None:
            class _FakeHands:
                def __init__(self) -> None:
                    self.acts: list[dict] = []
                    self.statuses: list[tuple] = []

                async def status(self, state, text="", steps=None):
                    self.statuses.append((state, text))

                async def call(self, path, body=None):
                    return {"ok": True}

                async def act(self, op):
                    self.acts.append(op)
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            cfg = config.load("minicpm")
            hands = _FakeHands()
            front = MiniCPMRealtimeFront(cfg, hands, log=lambda *_: None)
            # Simulate active System 2 task with a hanging speculative next_look
            blocked = asyncio.Event()

            async def _slow_s2():
                await blocked.wait()

            front._s2_task = asyncio.create_task(_slow_s2())
            front.next_look = asyncio.create_task(_slow_s2())
            front.task_open = True
            front._s2_state = "running"

            # 1) Manual takeover must cancel BOTH System 2 AND speculative next_look!
            front.user_input("click")
            front.user_input("key")
            await asyncio.sleep(0.02)
            self.assertTrue(front._s2_task.cancelled())
            self.assertIsNone(front.next_look)
            self.assertFalse(front.task_open)

            # 2) Same-breath STOP (new voice chunks arriving within 300ms pause < 600ms turn gap)
            front._halted_flag = False
            front._s2_task = asyncio.create_task(_slow_s2())
            front.task_open = True
            front._s2_state = "running"
            front._consumed_turn_seq = 1
            front._last_dispatched_turn_seq = 1
            front._consumed_voice_chunk_seq = 5
            front._last_dispatched_voice_chunk_seq = 3
            res = await front._execute_tool_call({"name": "cancel_task", "arguments": {"reason": "user said stop"}})
            self.assertTrue(res["stopped_background_task"])
            await asyncio.sleep(0.02)
            self.assertTrue(front._s2_task.cancelled())

            # 3) Dual-System blocks unauthorized raw S1 click; standalone S1 enforces macOS op contract
            blocked_res = await front._execute_tool_call({"name": "click", "arguments": {"x": 500, "y": 500}})
            if front._s2_available():
                self.assertFalse(blocked_res["ok"])
            front.rt["force_system1_only"] = True
            front._last_shot_meta = {"origin_x": 0.0, "origin_y": 0.0, "width": 1280.0, "height": 720.0, "pt_per_px": 1.0}
            hands.acts.clear()
            await front._execute_tool_call({"name": "click", "arguments": {"x": 500, "y": 500, "right": True}})
            await front._execute_tool_call({"name": "click", "arguments": {"x": 500, "y": 500, "double": True}})
            await front._execute_tool_call({"name": "drag", "arguments": {"x1": 100, "y1": 100, "x2": 300, "y2": 300}})
            self.assertEqual(hands.acts[0]["op"], "right")
            self.assertEqual(hands.acts[1]["op"], "double")
            self.assertEqual(hands.acts[2]["op"], "drag")
            self.assertIn("path", hands.acts[2])
            self.assertEqual(len(hands.acts[2]["path"]), 2)

        asyncio.run(_run())

    def test_speak_hush_echo_gate_ordering(self) -> None:
        from glide_brain import config
        from glide_brain.captions import CaptionFront

        async def _run() -> None:
            events: list[bool] = []

            class _FakeHands:
                async def set_speaking(self, active: bool) -> None:
                    events.append(bool(active))

                async def status(self, *a, **kw):
                    pass

            cfg = config.load("deepseek")
            front = CaptionFront(cfg, _FakeHands(), log=lambda *_: None)
            # Calling hush() when idle must NEVER emit set_speaking(False)
            front.hush()
            await asyncio.sleep(0.02)
            self.assertEqual(events, [])

        asyncio.run(_run())

    def test_r3_fail_closed_parse_json_and_incremental_nested_arrays(self) -> None:
        from glide_brain.llm import parse_json

        # Missing closing brace MUST parse only the authoritative root actions (never rejected.actions!)
        missing_brace = '{"rejected": {"actions": [{"type": "key", "combo": "cmd+t"}]}, "actions": [{"type": "done", "outcome": "answered", "say": "OK"}]'
        parsed = parse_json(missing_brace)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.get("actions"), [{"type": "done", "outcome": "answered", "say": "OK"}])

        # Mid-array truncated payload with rejected.actions MUST fail closed (never recover cmd+t!)
        mid_trunc = '{"rejected": {"actions": [{"type": "key", "combo": "cmd+t"}]}, "actions": [{"type": "done"'
        self.assertIsNone(parse_json(mid_trunc))

        # Incremental parser rejects root arrays and nested arrays inside actions
        p1 = IncrementalActionsParser()
        self.assertEqual(p1.feed('[{"actions": [{"type": "key", "combo": "cmd+t"}]}]'), [])
        p2 = IncrementalActionsParser()
        self.assertEqual(
            p2.feed('{"actions": [[{"type": "key", "combo": "cmd+t"}], {"type": "done", "outcome": "answered", "say": "OK"}]}'),
            [{"type": "done", "outcome": "answered", "say": "OK"}],
        )

    def test_r3_kv_strict_image_cap_and_telemetry_action_count(self) -> None:
        from glide_brain.clock import ActionTiming, TelemetryLog

        kv = SharedKVWindow("SYS", max_live_images=2)
        kv.commit_turn("t0", ["a", "b"], {"actions": []})
        msgs = kv.build_messages("t1", ["c1", "c2", "c3", "c4"])
        img_parts = sum(
            1
            for m in msgs
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        )
        self.assertEqual(img_parts, 2)

        tl = TelemetryLog()
        for idx in range(3):
            tl.record_action(ActionTiming(turn=1, index=idx, command="click"))
        self.assertEqual(tl.summary()["actions"], 3)

    def test_r3_controller_stop_cleanup_lease_and_repeat_preempt(self) -> None:
        from glide_brain import config
        from glide_brain.captions import CaptionFront
        from glide_brain.controller import VisionController
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        async def _run() -> None:
            class _FakeHands:
                def __init__(self) -> None:
                    self.acts: list[dict] = []

                async def status(self, *a, **kw):
                    pass

                async def call(self, *a, **kw):
                    return {"ok": True}

                async def act(self, op):
                    self.acts.append(op)
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            cfg = config.load("deepseek")
            hands = _FakeHands()
            front = CaptionFront(cfg, hands, log=lambda *_: None)

            # 1) Controller.stop() sets _stop and cleanup does NOT release keys owned by replacement task
            ep_old = front.arbiter.acquire("s0_controller")
            ctrl = VisionController(front, "def control(io):\n    pass\n", "test", lease=("s0_controller", ep_old))
            ctrl.held_keys.add("space")
            ctrl.stop()
            self.assertTrue(ctrl._stop.is_set())
            front.arbiter.preempt("switch")
            front.arbiter.acquire("s1_fast")
            await ctrl._cleanup()
            self.assertEqual(hands.acts, [])

            # 2) Repeat aborts after preemption behind _audio_gate
            ep2 = front.arbiter.acquire("s2_planner", force=True)
            front._active_lease = ("s2_planner", ep2)
            front._audio_gate.clear()
            act = {"type": "repeat", "do": {"type": "key", "combo": "space", "irreversible": False}, "times": 1, "every_ms": 500}
            work = asyncio.create_task(front._reflex("test", act))
            await asyncio.sleep(0.015)
            front.arbiter.preempt("stop")
            front.arbiter.acquire("s1_fast")
            front._gen += 1
            front._audio_gate.set()
            await work
            self.assertEqual(hands.acts, [])

            # 3) MiniCPM run_controller releases lease on AST error and rejects delayed tool after takeover
            mc = MiniCPMRealtimeFront(config.load("minicpm"), hands, log=lambda *_: None)
            mc.rt["force_system1_only"] = True
            mc._allow_controller = True
            bad_ctrl = await mc._execute_tool_call({"name": "run_controller", "arguments": {"code": "def step(a,b,c): pass"}})
            self.assertFalse(bad_ctrl["ok"])
            self.assertEqual(mc.arbiter.owner, "idle")
            mc._step_in_flight = True
            ep_before = mc._step_epoch
            mc.user_input("click")
            mc.user_input("key")
            self.assertGreater(mc._step_epoch, ep_before)
            mc._halted_flag = False
            stale = await mc._execute_tool_call({"name": "key", "arguments": {"combo": "return"}}, expected_epoch=ep_before)
            self.assertFalse(stale["ok"])
            self.assertEqual(hands.acts, [])

        asyncio.run(_run())

    def test_r3_find_text_box_clipping_and_scale_invariant_ring_lock(self) -> None:
        import cv2
        import numpy as np
        from glide_brain.controller_worker import IO

        class _FakeFrames:
            width = 320
            height = 120

            def latest(self):
                return (0, 0.0, None)

        io = IO(_FakeFrames())
        rgb = np.full((120, 320, 3), 20, dtype=np.uint8)
        cv2.putText(rgb, "START", (240, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        hits = io.find_text(rgb, ["START"], box=(-60, -10, 350, 140))
        self.assertTrue(all(h["x"] >= 0 and h["y"] >= 0 for h in hits))

        # Scale-invariant lock detection: 12x12 vs 24x24 green status ROI must classify identically!
        img_s = np.full((120, 320, 3), 50, dtype=np.uint8)
        cv2.circle(img_s, (160, 60), 10, (40, 235, 130), 2)
        img_s[10:22, 10:22] = (40, 235, 130)  # 12x12 green lock ROI
        c_small = io.ring_cursor(img_s, (120, 30, 200, 90), lock_box=(10, 10, 22, 22))
        img_l = np.full((120, 320, 3), 50, dtype=np.uint8)
        cv2.circle(img_l, (160, 60), 10, (40, 235, 130), 2)
        img_l[10:34, 10:34] = (40, 235, 130)  # 24x24 green lock ROI
        c_large = io.ring_cursor(img_l, (120, 30, 200, 90), lock_box=(10, 10, 34, 34))
        self.assertIsNotNone(c_small)
        self.assertIsNotNone(c_large)
        self.assertEqual(c_small["locked"], c_large["locked"])
        self.assertTrue(c_small["locked"])

    def test_r3_parse_json_rejects_nested_broken_and_trailing_done(self) -> None:
        from glide_brain.llm import parse_json

        # Nested `"actions"` inside broken outer object must fail closed
        self.assertIsNone(parse_json('{"rejected": {"actions": [{"type": "click", "id": 19}]}, "broken": [1, 2}'))
        # Trailing `"done": true` after malformed actions array must fail closed (never drop done)
        self.assertIsNone(parse_json('{"actions": [{"type": "click", "id": 19}, {"bad": :}], "done": true}'))
        # Truncated array mid-stream must fail closed
        self.assertIsNone(parse_json('{"actions": [{"type": "click", "id": 19}, {"type": "click", "x": 1'))
        # Authoritative nested-rejected + done missing final brace keeps done=True
        res = parse_json('{"rejected": {"actions": [{"type": "click", "id": 19}]}, "done": true')
        self.assertIsNotNone(res)
        self.assertTrue(res.get("done"))
        self.assertNotIn("actions", res)
        # Round-3 Codex adversarial 3-pack: ALL MUST FAIL CLOSED (None)
        self.assertIsNone(parse_json('[{"actions":[{"type":"key","combo":"cmd+t"}]}'))
        self.assertIsNone(parse_json('{"actions":[{"type":"key","combo":"cmd+t"},{"bad": :}],"done":true,"meta":[]}'))
        self.assertIsNone(parse_json('{"rejected":{"memo":"} "x","actions":[{"type":"key","combo":"cmd+t"}]}'))

    def test_r4_scale_invariant_geometry_and_kv_screen_retention(self) -> None:
        import numpy as np
        from glide_brain.belief import SharedKVWindow
        from glide_brain.controller_worker import IO

        # 1) SharedKVWindow retains authoritative current screen (index 0) even with excess attachments
        kv = SharedKVWindow("sys", max_live_images=2)
        msgs = kv.build_messages("look", ["CURRENT_SCREEN", "ONSET1", "ONSET2", "ONSET3"])
        imgs = [p["image_url"]["url"] for p in msgs[-1]["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
        self.assertEqual(len(imgs), 2)
        self.assertTrue(imgs[0].endswith("CURRENT_SCREEN"))
        self.assertTrue(imgs[1].endswith("ONSET3"))

        # 2) Terrain coverage stays consistent across heights 60, 120, 240
        class _Frames:
            def __init__(self, w, h):
                self.width, self.height = w, h

            def latest(self):
                return (0, 0.0, None)

        for h in (60, 120, 240):
            w = h * 4
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            y_surf = int(round(h * 0.55))
            # Two blue banks with a gap in the middle and a white bridge across the gap
            rgb[y_surf:, int(w * 0.05) : int(w * 0.35)] = (20, 80, 220)
            rgb[y_surf:, int(w * 0.65) : int(w * 0.95)] = (20, 80, 220)
            rgb[max(0, y_surf - 2) : min(h, y_surf + 3), int(w * 0.30) : int(w * 0.70)] = (245, 245, 245)
            io = IO(_Frames(w, h))
            gaps = io.terrain_gaps(rgb, box=(0, 0, w, h), min_gap_w=max(8, int(w * 0.15)), max_gap_w=int(w * 0.5))
            self.assertEqual(len(gaps), 1, f"expected 1 gap at height={h}")
            self.assertTrue(gaps[0]["covered"], f"expected covered=True at height={h}, got {gaps[0]}")

        # 3) Horizontal bars assign identical slots across 1x, 2x, 4x scales
        slots_by_scale = []
        for s in (1, 2, 4):
            rgb = np.zeros((50 * s, 200 * s, 3), dtype=np.uint8)
            rgb[15 * s : 20 * s, 10 * s : 30 * s] = (30, 230, 80)
            rgb[15 * s : 20 * s, 42 * s : 62 * s] = (30, 230, 80)
            io = IO(_Frames(200 * s, 50 * s))
            bars = io.horizontal_bars(rgb, box=(0, 0, 70 * s, 50 * s), min_w=10 * s, max_h=12 * s, slots=2)
            slots_by_scale.append([b["slot"] for b in bars])
        self.assertEqual(slots_by_scale, [[0, 1], [0, 1], [0, 1]])

    def test_r4_minicpm_stop_blocks_same_unit_tool_and_idle_cleanup_safety(self) -> None:
        from glide_brain import config
        from glide_brain.captions import CaptionFront
        from glide_brain.controller import VisionController
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        async def _run() -> None:
            class _RecHands:
                def __init__(self):
                    self.acts = []

                async def status(self, *a, **kw):
                    pass

                async def call(self, *a, **kw):
                    return {"ok": True}

                async def act(self, op):
                    self.acts.append(op)
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            hands = _RecHands()
            mc = MiniCPMRealtimeFront(config.load("minicpm"), hands, log=lambda *_: None)
            mc.rt["force_system1_only"] = True
            ep = mc._step_epoch
            r_done = await mc._execute_tool_call({"name": "done", "arguments": {"outcome": "stopped", "say": "Stopped"}}, expected_epoch=ep)
            self.assertTrue(r_done["ok"])
            self.assertFalse(mc._pending_task_done)
            r_next = await mc._execute_tool_call({"name": "key", "arguments": {"combo": "return"}}, expected_epoch=ep)
            self.assertFalse(r_next["ok"])
            self.assertEqual(hands.acts, [])

            # Controller cleanup MUST NOT send hold([]) after its lease was released back to idle!
            front = CaptionFront(config.load("deepseek"), hands, log=lambda *_: None)
            c_ep = front.arbiter.acquire("s0_controller")
            ctrl = VisionController(front, "def control(io):\n    pass\n", "test", lease=("s0_controller", c_ep))
            ctrl.held_keys.add("right")
            front.arbiter.release("s0_controller", epoch=c_ep)
            self.assertEqual(front.arbiter.owner, "idle")
            await ctrl._cleanup()
            self.assertEqual(hands.acts, [])

            # Executor unleased call acquires temporary s1_fast lease so arbiter is NEVER idle during act!
            owners_seen = []

            async def _rec_act(op):
                owners_seen.append(front.arbiter.owner)
                return {"ok": True}

            hands.act = _rec_act
            front._active_lease = None
            self.assertEqual(front.arbiter.owner, "idle")
            await front._perform({"op": "key", "combo": "cmd+t"})
            self.assertEqual(owners_seen, ["s1_fast"])
            self.assertEqual(front.arbiter.owner, "idle")

        asyncio.run(_run())

    def test_r5_malformed_quoted_brace_and_takeover_and_bridge_cancel_isolation(self) -> None:
        from glide_brain import config
        from glide_brain.llm import parse_json
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        # 1) Nested rejected object with sneaky quoted closing brace MUST fail closed!
        self.assertIsNone(parse_json('{"rejected":{"memo":"x "}" y","actions":[{"type":"key","combo":"cmd+t"}]}'))
        # Valid flat object with unescaped quote in memo still recovers cleanly
        self.assertEqual(
            parse_json('{"memo": "click the ">" button", "actions": [{"type": "click", "id": 19}]}'),
            {"actions": [{"type": "click", "id": 19}]},
        )

        # 2) MiniCPM manual takeover sets _takeover_turn_seq, clears _standalone_q, marks _transport_dirty,
        # and rejects silent-rearm tools with 0 new human speech!
        async def _run() -> None:
            class _RecHands:
                def __init__(self):
                    self.acts = []

                async def status(self, *a, **kw):
                    pass

                async def call(self, *a, **kw):
                    return {"ok": True}

                async def act(self, op):
                    self.acts.append(op)
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            hands = _RecHands()
            mc = MiniCPMRealtimeFront(config.load("minicpm"), hands, log=lambda *_: None)
            mc.rt["force_system1_only"] = True
            mc.on_listen_on()
            mc.feed(b"\x00\x20" * 1600)
            mc._consumed_turn_seq = mc._speech_turn_seq
            mc._step_in_flight = True
            mc.user_input("click")
            mc.user_input("key")
            self.assertTrue(mc._transport_dirty)
            self.assertEqual(len(mc._standalone_q), 0)
            # Silent PTT rearm (0 new speech): key_down clears _halted_flag, but _consumed_turn_seq <= _takeover_turn_seq!
            mc.key_down()
            res = await mc._execute_tool_call({"name": "key", "arguments": {"combo": "return"}})
            self.assertFalse(res["ok"])
            self.assertEqual(hands.acts, [])
            # Initial corrupt JPEG with shot_meta=None rejects coordinate click cleanly!
            mc._speech_turn_seq += 1
            mc._consumed_turn_seq = mc._speech_turn_seq
            mc._last_shot_meta = {"origin_x": -1170.0, "origin_y": 0.0, "width": 1280.0, "height": 720.0, "pt_per_px": 1.0}
            bad_pt = await mc._execute_tool_call({"name": "click", "arguments": {"x": 500, "y": 500}}, shot_meta=None)
            self.assertFalse(bad_pt["ok"])
            self.assertEqual(hands.acts, [])

            # 3) Bridge response.cancel clears partial PCM buffer AND preserves post-cancel Task B units!
            class _FakeWS:
                def __init__(self):
                    self.sent = []

                async def send(self, txt):
                    self.sent.append(txt)

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
            )
            sess._audio_f32_buf.extend(b"\x00\x00\x80\x3f" * 4000)
            await sess._handle_client_event({"type": "response.cancel"})
            self.assertEqual(len(sess._audio_f32_buf), 0)
            cgen_b = sess._cancel_gen
            sess._enqueue_unit_prioritizing_speech(b"\x00\x00\x80\x3f" * 16000)
            item = sess._unit_q.get_nowait()
            self.assertEqual(item[1], cgen_b)

        asyncio.run(_run())

    def test_r6_unspaced_sse_trailing_array_incremental_and_fresh_ts(self) -> None:
        import math
        from glide_brain.belief import IncrementalActionsParser
        from glide_brain.controller import VisionController
        from glide_brain.llm import parse_json

        # 1) Leading valid root object followed by a trailing array MUST NOT promote nested array actions!
        res = parse_json('{"done":true,"actions":[]} [{"actions":[{"type":"key","combo":"cmd+t"}]}]')
        self.assertEqual(res, {"done": True, "actions": []})

        # 2) IncrementalActionsParser rejects quoted-brace malformed nested payload across all chunk sizes!
        bad_payload = '{"rejected":{"memo":"x "}" y","actions":[{"type":"key","combo":"cmd+t"}]}'
        for w in (1, 2, 3, 7, 13, len(bad_payload)):
            p = IncrementalActionsParser()
            got = []
            for i in range(0, len(bad_payload), w):
                got.extend(p.feed(bad_payload[i : i + w]))
            self.assertEqual(got, [], f"chunk width {w} leaked {got}")

        # 3) Controller timestamp validator rejects NaN, +inf, -inf, future (+600s), 0, negative, and stale
        now = 1000.0
        self.assertTrue(VisionController._fresh_ts(999.8, now, 0.6))
        for bad_ts in (None, False, 0.0, -5.0, float("nan"), float("inf"), float("-inf"), now + 600.0, now - 2.0):
            self.assertFalse(VisionController._fresh_ts(bad_ts, now, 0.6), f"should reject {bad_ts!r}")
        self.assertTrue(math.isfinite(999.8))

    def test_r7_zoom_binds_display_metadata_and_bridge_default_cancel_gen(self) -> None:
        from glide_brain import config
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        async def _run() -> None:
            class _RecHands:
                async def status(self, *a, **kw):
                    pass

                async def call(self, *a, **kw):
                    return {"ok": True}

                async def act(self, op):
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            mc = MiniCPMRealtimeFront(config.load("minicpm"), _RecHands(), log=lambda *_: None)
            mc.rt["force_system1_only"] = True
            meta_a = {"origin_x": 1920.0, "origin_y": 0.0, "width": 1000.0, "height": 1000.0, "pt_per_px": 1.0}
            meta_b = {"origin_x": -1920.0, "origin_y": 0.0, "width": 1000.0, "height": 1000.0, "pt_per_px": 1.0}
            mc._last_shot_meta = dict(meta_a)
            res = await mc._execute_tool_call(
                {"name": "zoom", "arguments": {"x1": 300, "y1": 300, "x2": 700, "y2": 700}},
                shot_meta=meta_a,
            )
            self.assertTrue(res["ok"])
            # Concurrent background refresh switches _last_shot_meta to Display B before zoom capture starts
            mc._last_shot_meta = dict(meta_b)
            self.assertEqual(mc._zoom_meta["origin_x"], 1920.0)

            # Bridge _emit_function_call with default expected_cancel_gen stops immediately on response.cancel!
            sent = []

            class _SlowWS:
                async def send(self, txt):
                    ev = json.loads(txt)
                    sent.append(ev["type"])
                    if ev["type"] == "response.created":
                        await sess._handle_client_event({"type": "response.cancel"})

            sess = MiniCPMDuplexBridgeSession(
                _SlowWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
            )
            ok = await sess._emit_function_call("call_1", "browser_click", {"ref": "e1"})
            self.assertFalse(ok)
            self.assertEqual(sent, ["response.created"])

        asyncio.run(_run())

    def test_r8_voice_cancel_stale_verify_bridge_unblock_zoom_fail_closed_and_effort(self) -> None:
        import base64
        from glide_brain import config, llm, realtime
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront, make_blank_frame_jpeg

        async def _run() -> None:
            # 1) LLM explicit effort="high" overrides think_extra={"reasoning_effort": "low"} from request #1!
            m = llm.LLM({"model": "m", "key": "K", "base_url": "http://x", "api": "chat", "think_extra": {"reasoning_effort": "low"}})
            efforts = []

            async def _fake_stream(body, started):
                efforts.append(body.get("reasoning_effort"))
                started.set()
                if len(efforts) == 1:
                    return (None, {}, "no JSON in reply", False)
                if len(efforts) == 2:
                    return (None, {}, "thinks aloud instead of answering", False)
                return ({"actions": []}, {}, "", False)

            m._stream = _fake_stream
            res = await m.act("sys", "usr", None, effort="high")
            self.assertEqual(res, {"actions": []})
            self.assertEqual(efforts, ["high", "high", "high"])

            # 2) Zoom fallback with missing origin_x/origin_y MUST fail closed!
            class _NoOriginHands:
                async def status(self, *a, **kw):
                    pass

                async def call(self, path, body=None):
                    return {"error": "region failed"}

                async def observe(self, **kw):
                    return {"screenshot": {"image": base64.b64encode(make_blank_frame_jpeg()).decode("ascii"), "width": 640, "height": 360}}

                async def act(self, op):
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            mc = MiniCPMRealtimeFront(config.load("minicpm"), _NoOriginHands(), log=lambda *_: None)
            mc._zoom_rect_norm = (200.0, 200.0, 800.0, 800.0)
            mc._zoom_meta = {"origin_x": 1920.0, "origin_y": 0.0, "width": 1280.0, "height": 720.0, "pt_per_px": 1.0}
            mc._zoom_ttl = 2
            _, _, _, f_ok, f_meta = await mc._capture_omni_frame(need_ax=False)
            self.assertFalse(f_ok)
            self.assertIsNone(f_meta)

            # 3) Bridge response.cancel immediately wakes pending S1 tool wait (0 ms, not 35s)
            #    AND late Task A function_call_output cannot overwrite Task B's _latest_obs_full!
            class _FakeWS:
                async def send(self, txt):
                    pass

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
            )
            ev_s1 = asyncio.Event()
            sess._tool_result_events["call_s1"] = ev_s1
            sess._tool_result_owners["call_s1"] = ("s1", 0)
            sess._waiting_tool_id = "call_s1"
            await sess._handle_client_event({"type": "response.cancel"})
            self.assertTrue(ev_s1.is_set())
            self.assertNotIn("call_s1", sess._tool_result_events)

            # Late Task A result rejected; active Task B result accepted!
            sess._s2_gen = 2
            sess._s2_stopped = False
            ev_b = asyncio.Event()
            sess._tool_result_events["call_b"] = ev_b
            sess._tool_result_owners["call_b"] = ("s2", 2)
            sess._waiting_tool_id = "call_b"
            await sess._handle_client_event({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_b", "output": "SNAP_B"},
            })
            self.assertEqual(sess._latest_obs_full, "SNAP_B")
            self.assertTrue(ev_b.is_set())
            await sess._handle_client_event({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "call_a_stale", "output": "SNAP_A_STALE"},
            })
            self.assertEqual(sess._latest_obs_full, "SNAP_B")

            # 4) RealtimeFront _execute & _finish generation/turn isolation:
            #    Cancelled voice task A NEVER executes into B's PID 22, and stale _finish NEVER verifies against B!
            acts = []
            verified = []
            status_ev = asyncio.Event()

            class _RecHands2:
                async def observe(self, **kw):
                    return {"app": "AppB", "window": "W", "pid": 22, "elements": [], "apps": ["AppB"]}

                async def call(self, path, body=None):
                    return {"pid": 22, "apps": ["AppB"], "own_pid": 1}

                async def act(self, op):
                    acts.append(op)
                    return {"ok": True}

                async def status(self, state, text=None, steps=None):
                    if state == "done" and text == "A-done":
                        status_ev.set()
                        await asyncio.sleep(0.05)

                async def note(self, text):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=False, verify=True)
            f = realtime.RealtimeFront(cfg, _RecHands2(), log=lambda *_: None)
            f.obs = {"app": "AppA", "window": "W", "pid": 11, "elements": []}
            f.work_pid = 11
            f.request = "Task A"
            f.said = "Task A"

            gate = asyncio.Event()

            async def _slow_recheck():
                await gate.wait()
                return False, False

            f._recheck_turn_revision = _slow_recheck
            t_exec = asyncio.create_task(
                f._execute([{"call_id": "c1", "name": "type_text", "arguments": json.dumps({"text": "OLD-A"})}], "")
            )
            await asyncio.sleep(0.01)
            # Switch to Task B (PID 22)
            f._gen += 1
            f.turn += 1
            f.obs = {"app": "AppB", "window": "W", "pid": 22, "elements": []}
            f.work_pid = 22
            f.request = "Task B"
            gate.set()
            await t_exec
            self.assertEqual(acts, [])
            self.assertEqual(f.unmet, {})

            # Stale _finish suspended in hands.status while Task B starts MUST NOT spawn _verify!
            async def _rec_verify(*a, **kw):
                verified.append(a)

            f._verify = _rec_verify
            f.steps = ["Click OK"]
            gen_a, turn_a = f._gen, f.turn
            t_fin = asyncio.create_task(f._finish("A-done", origin_gen=gen_a, origin_turn=turn_a))
            await status_ev.wait()
            f._gen += 1
            f.turn += 1
            await t_fin
            await asyncio.sleep(0.02)
            self.assertEqual(verified, [])

        asyncio.run(_run())

    def test_r9_submit_ws_isolation_stale_obs_edge_zoom_and_s2_step_cleanup(self) -> None:
        import base64
        from glide_brain import config, realtime
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront, make_blank_frame_jpeg
        from glide_brain.semantic_gate import FastRoute

        async def _run() -> None:
            # 1) P0-A: Late Task A WS response arriving while Task B is routing MUST NOT execute!
            acts: list[dict] = []
            route_gate = asyncio.Event()
            obs_gate = asyncio.Event()
            verify_calls: list[dict] = []

            class _R9Hands:
                def __init__(self) -> None:
                    self.block_obs = False

                async def observe(self, **kw):
                    if self.block_obs:
                        await obs_gate.wait()
                        return {"app": "AppA", "window": "WA", "pid": 11, "elements": [], "screenshot": {"image": base64.b64encode(make_blank_frame_jpeg()).decode("ascii")}}
                    return {"app": "AppB", "window": "WB", "pid": 22, "elements": [], "screenshot": {"image": base64.b64encode(make_blank_frame_jpeg()).decode("ascii")}}

                async def call(self, path, body=None):
                    return {"pid": 22, "apps": ["AppB"], "own_pid": 1}

                async def act(self, op):
                    acts.append(op)
                    return {"ok": True}

                async def status(self, *a, **kw):
                    pass

                async def note(self, *a, **kw):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=True, verify=True)
            h = _R9Hands()
            f = realtime.RealtimeFront(cfg, h, log=lambda *_: None)
            f.obs = {"app": "AppA", "window": "WA", "pid": 11, "elements": []}
            f.work_pid = 11
            f._ask()

            async def _slow_route(text, **kw):
                await route_gate.wait()
                return FastRoute(mode="answer", answer="B-ok")

            f.semantic_gate.route_fast = _slow_route
            f.submit("Task B")
            await asyncio.sleep(0.01)
            await f._on_event({
                "type": "response.done",
                "response": {
                    "id": "r_old_a",
                    "status": "completed",
                    "output": [{"type": "function_call", "call_id": "c_old", "name": "type_text", "arguments": json.dumps({"text": "OLD-A"})}],
                },
            })
            await asyncio.sleep(0.02)
            self.assertEqual(acts, [])
            route_gate.set()
            await asyncio.sleep(0.02)

            # 2) P0-B & P1-A: Stale _observe and _verify_check from Task A MUST NOT overwrite Task B obs or call checker!
            h.block_obs = True
            f.obs = {"app": "AppA", "window": "WA", "pid": 11, "elements": []}
            gen_a, turn_a = f._gen, f.turn
            t_obs = asyncio.create_task(f._observe())

            async def _rec_checker(msgs, **kw):
                verify_calls.append({"msgs": msgs})
                return {"agree": True, "seen": "ok", "say": ""}

            f.vision.json = _rec_checker
            f.checker.json = _rec_checker
            t_vchk = asyncio.create_task(f._verify_check("Task A", ["Click"], "Done A", turn=turn_a, gen0=gen_a))
            await asyncio.sleep(0.01)
            # Switch to Task B with PID 22
            f._gen += 1
            f.turn += 1
            f.obs = {"app": "AppB", "window": "WB", "pid": 22, "elements": []}
            obs_gate.set()
            await t_obs
            v_res = await t_vchk
            self.assertEqual(f.obs["pid"], 22)
            self.assertIsNone(v_res)
            self.assertEqual(verify_calls, [])

            # 3) P0-G: Edge zoom on Display A MUST clamp crop inside Display A and reject Display B pixels!
            req_rects: list[list[float]] = []

            class _EdgeHands:
                async def status(self, *a, **kw):
                    pass

                async def call(self, path, body=None):
                    if path == "/screenshot" and body and "rect" in body:
                        req_rects.append(list(body["rect"]))
                        # Simulate buggy cross-display response from Display B
                        return {
                            "image": base64.b64encode(make_blank_frame_jpeg()).decode("ascii"),
                            "width": 40,
                            "height": 40,
                            "origin_x": 3440.0,
                            "origin_y": 0.0,
                            "disp_origin_x": 3440.0,
                            "disp_origin_y": 0.0,
                            "display_w": 1520.0,
                            "display_h": 900.0,
                            "pt_per_px": 1.0,
                        }
                    return {"ok": True}

                async def observe(self, **kw):
                    return {"screenshot": {"image": base64.b64encode(make_blank_frame_jpeg()).decode("ascii"), "origin_x": 3440.0, "origin_y": 0.0, "width": 1520, "height": 900, "pt_per_px": 1.0}}

                async def act(self, op):
                    return {"ok": True}

                async def flush_audio(self, gen):
                    pass

            mc = MiniCPMRealtimeFront(config.load("minicpm"), _EdgeHands(), log=lambda *_: None)
            mc._zoom_rect_norm = (995.0, 480.0, 1000.0, 520.0)
            mc._zoom_meta = {"origin_x": 1920.0, "origin_y": 0.0, "width": 1520.0, "height": 900.0, "display_w": 1520.0, "display_h": 900.0, "pt_per_px": 1.0}
            mc._zoom_ttl = 2
            _, _, _, ok_edge, meta_edge = await mc._capture_omni_frame(need_ax=False)
            self.assertFalse(ok_edge)
            self.assertIsNone(meta_edge)
            if req_rects:
                rx, ry, rw, rh = req_rects[0]
                self.assertGreaterEqual(rx, 1920.0)
                self.assertLessEqual(rx + rw, 1920.0 + 1520.0)

            # 4) P1-B: S2 switch clears _s2_steps and purges stale S2 completion notices!
            class _FakeWS:
                async def send(self, txt):
                    pass

            class _IdlePlanner:
                async def complete(self, *a, **kw):
                    await asyncio.sleep(5)
                    return {"calls": [], "content": ""}

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_IdlePlanner(),
            )
            sess._s2_steps = ['browser_type({"text":"OLD-A"})']
            sess._standalone_q.append("System 2 completed all web tasks: OLD-A")
            sess._standalone_q.append("Current browser view:\nPage B")
            sess._human_speech_since_dispatch = True
            sess._dispatch_system2("Task B", "switch")
            self.assertEqual(sess._s2_steps, [])
            self.assertEqual(list(sess._standalone_q), ["Current browser view:\nPage B"])
            sess._stop_system2()

        asyncio.run(_run())

    def test_r10_fifo_response_created_retire_on_submit_edge_1000_and_bridge_errors(self) -> None:
        from glide_brain import config, realtime
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.minicpm_realtime import MiniCPMRealtimeFront

        async def _run() -> None:
            # 1) P0-1: Delayed response.created for Task A uses FIFO _pending_asks, NEVER inherits Task B's gen/turn!
            acts: list[dict] = []

            class _H:
                async def observe(self, **kw):
                    return {"app": "AppB", "window": "WB", "pid": 22, "elements": []}

                async def call(self, path, body=None):
                    return {"pid": 22, "apps": ["AppB"], "own_pid": 1}

                async def act(self, op):
                    acts.append(op)
                    return {"ok": True}

                async def status(self, *a, **kw):
                    pass

                async def note(self, *a, **kw):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=False)
            f = realtime.RealtimeFront(cfg, _H(), log=lambda *_: None)
            f._ask()  # Task A ask (turn 0, gen 0)
            f._gen += 1
            f.turn += 1
            f._ask()  # Task B ask (turn 1, gen 1)
            # Delayed Task A response.created arrives FIRST -> must bind to (0, 0), NOT (1, 1)!
            await f._on_event({"type": "response.created", "response": {"id": "resp_a"}})
            await f._on_event({
                "type": "response.done",
                "response": {
                    "id": "resp_a",
                    "status": "completed",
                    "output": [{"type": "function_call", "call_id": "ca", "name": "type_text", "arguments": json.dumps({"text": "OLD-A"})}],
                },
            })
            await asyncio.sleep(0.02)
            self.assertEqual(acts, [])

            # 2) P0-2: submit("Task B") immediately retires Task A's resumable state!
            f.task_open = True
            f.request = "Task A"
            f.t_first_action = 1.0
            f.t_task = 1.0
            f.submit("Task B")
            self.assertFalse(f.task_open)
            self.assertEqual(f.request, "")
            self.assertEqual(f.t_first_action, 0.0)
            if f._route_task:
                f._route_task.cancel()

            # 3) P0-9: Normalized endpoint 1000 stays strictly inside Display A's half-open frame!
            mc = MiniCPMRealtimeFront(config.load("minicpm"), _H(), log=lambda *_: None)
            meta_a = {"origin_x": 1920.0, "origin_y": 0.0, "display_w": 1520.0, "display_h": 900.0, "pt_per_px": 1.0}
            pt = mc._norm_to_screen_pt(1000.0, 1000.0, meta=meta_a)
            self.assertIsNotNone(pt)
            self.assertLess(pt[0], 1920.0 + 1520.0)
            self.assertLess(pt[1], 900.0)
            self.assertGreaterEqual(pt[0], 1920.0)
            self.assertGreaterEqual(pt[1], 0.0)

            # 4) P1-1 & P1-2: Textual "### Error" not logged as completed step & failed terminate retries!
            class _FakeWS:
                async def send(self, txt):
                    pass

            planner_calls = []

            class _Planner:
                async def complete(self, msgs, **kw):
                    planner_calls.append(len(msgs))
                    if len(planner_calls) == 1:
                        return {"calls": [{"name": "browser_click", "arguments": '{"ref":"e1"}'}], "content": ""}
                    if len(planner_calls) == 2:
                        return {"calls": [{"name": "terminate", "arguments": "{}"}], "content": ""}
                    return {"calls": [], "content": "Finished after retry"}

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_Planner(),
            )
            sess._human_speech_since_dispatch = True
            sess._dispatch_system2("Do task", "start")
            # Wait for first tool call -> reply with textual "### Error"
            for _ in range(40):
                if sess._waiting_tool_id:
                    break
                await asyncio.sleep(0.01)
            cid1 = sess._waiting_tool_id
            await sess._handle_client_event({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": cid1, "output": "### Error\nElement not found"},
            })
            # Wait for terminate call -> reply with explicit {"ok": false, "error": "not finished"}
            for _ in range(40):
                if sess._waiting_tool_id and sess._waiting_tool_id != cid1:
                    break
                await asyncio.sleep(0.01)
            cid2 = sess._waiting_tool_id
            await sess._handle_client_event({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": cid2, "output": json.dumps({"ok": False, "error": "not finished"})},
            })
            await asyncio.wait_for(sess._s2_task, timeout=2.0)
            self.assertEqual(sess._s2_steps, [])
            self.assertEqual(len(planner_calls), 3)

        asyncio.run(_run())

    def test_r11_voice_switch_retire_move_stop_point_1000_and_bridge_round_limit(self) -> None:
        from glide_brain import config, realtime
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession
        from glide_brain.semantic_gate import FastRoute, TurnVerdict

        async def _run() -> None:
            # 1) P0-A & P0-B: Pointer drift during pending STOP classification MUST NOT drop STOP!
            class _H:
                async def observe(self, **kw):
                    return {"app": "AppA", "window": "WA", "pid": 11, "elements": []}

                async def call(self, path, body=None):
                    return {"pid": 11, "apps": ["AppA"], "own_pid": 1}

                async def act(self, op):
                    return {"ok": True}

                async def status(self, *a, **kw):
                    pass

                async def note(self, *a, **kw):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=True)
            f = realtime.RealtimeFront(cfg, _H(), log=lambda *_: None)
            f.task_open = True
            f.request = "Task A"
            f.t_first_action = 1.0
            f.t_task = 0.0
            f.set_aside = {"request": "Task A"}
            gate = asyncio.Event()

            async def _slow_stop(*a, **kw):
                await gate.wait()
                return TurnVerdict(intent="STOP", addressed=True, uncertain=False)

            f.semantic_gate.classify_turn = _slow_stop
            t_ptt = asyncio.create_task(f.key_up("stop"))
            await asyncio.sleep(0.01)
            f.user_input("move")  # casual drift during pending STOP classification
            self.assertIsNone(f._user_resume_task)
            gate.set()
            await t_ptt
            self.assertTrue(f._audio_stopped)
            self.assertFalse(f.task_open)

            # 2) P0-D: executor._point keeps normalized 1000 endpoint strictly inside half-open display bounds!
            f.shot = {"origin_x": 1920.0, "origin_y": 0.0, "width": 1520, "height": 900, "pt_per_px": 1.0, "display_w": 1520.0, "display_h": 900.0}
            pt = f._point({"x": 1520.0, "y": 900.0})
            self.assertLess(pt["x"], 3440.0)
            self.assertLess(pt["y"], 900.0)
            self.assertGreaterEqual(pt["x"], 1920.0)

            # 3) P1-A & P1-B: Textual TimeoutError & ### Result\nError: recognized, and round-limit notifies!
            self.assertTrue(MiniCPMDuplexBridgeSession._is_tool_error("TimeoutError: locator.click timed out"))
            self.assertTrue(MiniCPMDuplexBridgeSession._is_tool_error("### Result\nError: element detached"))
            self.assertFalse(MiniCPMDuplexBridgeSession._is_tool_error("### Result\nClicked Save"))

            class _FakeWS:
                async def send(self, txt):
                    pass

            class _AlwaysFailTerm:
                async def complete(self, msgs, **kw):
                    return {"calls": [{"name": "terminate", "arguments": "{}"}], "content": ""}

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_AlwaysFailTerm(),
            )
            sess._human_speech_since_dispatch = True
            sess._dispatch_system2("Task", "start")
            for _ in range(18):
                for _ in range(40):
                    if sess._waiting_tool_id:
                        break
                    await asyncio.sleep(0.005)
                cid = sess._waiting_tool_id
                await sess._handle_client_event({
                    "type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": cid, "output": "TimeoutError: not finished"},
                })
                await asyncio.sleep(0.005)
            await asyncio.wait_for(sess._s2_task, timeout=2.0)
            self.assertFalse(sess._s2_completed)
            self.assertEqual(sess._s2_steps, [])
            self.assertTrue(any("failed to complete" in m for m in sess._standalone_q))
            res = sess._dispatch_system2("retry", "start")
            self.assertEqual(res["status"], "incomplete")

        asyncio.run(_run())

    def test_r12_yield_lineage_scroll_stop_routing_gen_controller_arm_and_mcp_errors(self) -> None:
        from glide_brain import config, realtime
        from glide_brain.controller import VisionController
        from glide_brain.minicpm_duplex_bridge import MiniCPMDuplexBridgeSession

        async def _run() -> None:
            # 1) Yield lineage isolates Task A STOP from newer Task C after C yields!
            class _H:
                async def observe(self, **kw):
                    return {"app": "App", "window": "W", "pid": 11, "elements": []}

                async def call(self, path, body=None):
                    return {"pid": 11, "apps": ["App"], "own_pid": 1}

                async def act(self, op):
                    return {"ok": True}

                async def status(self, *a, **kw):
                    pass

                async def note(self, *a, **kw):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=False)
            f = realtime.RealtimeFront(cfg, _H(), log=lambda *_: None)
            gen_a = f._gen
            f.task_open = True
            f.t_first_action = 1.0
            f.t_task = 0.0
            f.user_input("scroll")
            self.assertTrue(f._is_same_task_yield(gen_a))
            if f._user_resume_task:
                f._user_resume_task.cancel()
            # Start Task C -> clears Task A's yield lineage
            f._retire_active_task()
            f._gen += 1
            f.task_open = True
            f.t_first_action = 1.0
            f.t_task = 0.0
            f.user_input("scroll")
            # Task A's gen_a MUST NOT match Task C's yield!
            self.assertFalse(f._is_same_task_yield(gen_a))
            if f._user_resume_task:
                f._user_resume_task.cancel()

            # 2) Superseded Task B routing_gen NEVER suppresses manual takeover on newer Task C!
            f._routing_gen = gen_a
            f._gen += 1
            f.task_open = True
            f.t_first_action = 1.0
            f.t_task = 0.0
            f.yielding = False
            f._user_takeover_times.clear()
            f.user_input("click")
            f.user_input("key")
            self.assertTrue(f._audio_stopped)

            # 3) VisionController(start_armed=False) stays alive (_can_act=True) while blocking actuation until armed!
            ctrl = VisionController(f, "def control(io):\n    io.click(10, 10)\n", "g", start_armed=False, log=lambda *_: None)
            f._audio_stopped = False
            self.assertTrue(ctrl._can_act())
            self.assertFalse(ctrl._actuation_allowed())
            ctrl.arm()
            self.assertTrue(ctrl._actuation_allowed())
            ctrl.stop()

            # 4) MCP isError, "Error executing tool ...", empty reply after failed terminate, AND valid "Error log exported" summary!
            self.assertTrue(MiniCPMDuplexBridgeSession._is_tool_error('{"isError": true, "content": [{"text": "boom"}]}'))
            self.assertTrue(MiniCPMDuplexBridgeSession._is_tool_error("Error executing tool browser_click: timeout"))

            class _FakeWS:
                async def send(self, txt):
                    pass

            class _ErrorLogOk:
                async def complete(self, msgs, **kw):
                    return {"calls": [], "content": "Error log exported successfully."}

            sess_ok = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_ErrorLogOk(),
            )
            sess_ok._human_speech_since_dispatch = True
            sess_ok._dispatch_system2("Export error log", "start")
            await asyncio.wait_for(sess_ok._s2_task, timeout=2.0)
            self.assertTrue(sess_ok._s2_completed)

            class _ErrorLogFail:
                async def complete(self, msgs, **kw):
                    return {"calls": [], "content": "Error log export failed. No file was saved."}

            sess_fail = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_ErrorLogFail(),
            )
            sess_fail._human_speech_since_dispatch = True
            sess_fail._dispatch_system2("Export error log", "start")
            await asyncio.wait_for(sess_fail._s2_task, timeout=2.0)
            self.assertFalse(sess_fail._s2_completed)

            step_n = [0]

            class _TermThenEmpty:
                async def complete(self, msgs, **kw):
                    step_n[0] += 1
                    if step_n[0] == 1:
                        return {"calls": [{"name": "terminate", "arguments": "{}"}], "content": ""}
                    return {"calls": [], "content": ""}

            sess = MiniCPMDuplexBridgeSession(
                _FakeWS(),
                exposed_model="glide",
                minicpm_url="ws://127.0.0.1:1/v1/realtime",
                minicpm_model="minicpm-o5-5-realtime",
                generate_audio=False,
                planner_llm=_TermThenEmpty(),
            )
            sess._browser_tools = [{"type": "function", "function": {"name": "terminate", "parameters": {}}}]
            sess._human_speech_since_dispatch = True
            sess._dispatch_system2("Task", "start")
            for _ in range(40):
                if sess._waiting_tool_id:
                    break
                await asyncio.sleep(0.01)
            cid = sess._waiting_tool_id
            await sess._handle_client_event({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": cid, "output": '{"isError": true, "content": "not done"}'},
            })
            await asyncio.wait_for(sess._s2_task, timeout=2.0)
            self.assertFalse(sess._s2_completed)
            self.assertEqual(sess._dispatch_system2("retry", "start")["status"], "incomplete")

        asyncio.run(_run())

    def test_p0_som_ruler_native_tools_think_norm_and_soft_bg_audio(self) -> None:
        import array
        from glide_brain import captions, config, realtime
        from glide_brain.semantic_gate import TurnVerdict

        async def _run() -> None:
            observed_calls: list[dict] = []
            act_calls: list[dict] = []
            screenshot_calls: list[dict] = []

            class _H:
                async def observe(self, **kw):
                    observed_calls.append(dict(kw))
                    return {
                        "app": "Finder",
                        "window": "Recents",
                        "pid": 42,
                        "elements": [{"id": 1, "role": "SearchField", "name": "Search", "x": 200, "y": 40, "w": 120, "h": 24}],
                        "screenshot": {
                            "image": "AAAA",
                            "width": 1600,
                            "height": 1000,
                            "origin_x": 0.0,
                            "origin_y": 0.0,
                            "pt_per_px": 1.0,
                        },
                    }

                async def call(self, path, body=None):
                    if path == "/screenshot":
                        screenshot_calls.append(dict(body or {}))
                        return {"image": "ZOOMED_RETINA", "width": 1280, "height": 800}
                    if path == "/grid":
                        return {}
                    return {"pid": 42, "apps": ["Finder", "Google Chrome"], "own_pid": 1}

                async def act(self, op):
                    act_calls.append(dict(op))
                    if op.get("op") == "find_files":
                        return {
                            "ok": True,
                            "count": 1,
                            "files": [{"path": "/Users/test/Documents/report.xlsx", "name": "report.xlsx", "size_kb": 42, "modified": "2026-12-30T10:00:00Z"}],
                        }
                    if op.get("op") in ("url", "open_path"):
                        return {"ok": True, "pid": 99}
                    return {"ok": True}

                async def status(self, *a, **kw):
                    pass

                async def note(self, *a, **kw):
                    pass

            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=False)
            f = captions.CaptionFront(cfg, _H(), log=lambda *_: None)

            # 1) _observe_safely enables crisp 1600px + SoM + pixel ruler mode!
            obs = await f._observe_safely()
            self.assertEqual(observed_calls[-1]["max_width"], 1600)
            self.assertEqual(observed_calls[-1]["ruler_mode"], "px")
            self.assertTrue(observed_calls[-1]["som"])
            f.obs, f.shot = obs, obs["screenshot"]

            # 2) Native find_files, open_path, open_url, and native high-DPI zoom dispatch cleanly!
            lbl, note, bad = await f._drive_act({"type": "find_files", "ext": "xlsx", "query": "report"})
            self.assertFalse(bad)
            self.assertIn("report.xlsx", note)
            self.assertEqual(act_calls[-1]["op"], "find_files")

            lbl, note, bad = await f._drive_act({"type": "open_path", "path": "/Users/test/Documents/report.xlsx", "reveal": True})
            self.assertFalse(bad)
            self.assertEqual(act_calls[-1]["op"], "open_path")
            self.assertTrue(act_calls[-1]["reveal"])
            self.assertEqual(f.work_pid, 99)

            lbl, note, bad = await f._drive_act({"type": "open_url", "url": "https://www.chess.com"})
            self.assertFalse(bad)
            self.assertEqual(act_calls[-1]["op"], "url")
            self.assertEqual(act_calls[-1]["url"], "https://www.chess.com")

            lbl, note, bad = await f._drive_act({"type": "zoom", "rect": [200, 100, 400, 300]})
            self.assertFalse(bad)
            self.assertEqual(len(screenshot_calls), 1)
            self.assertEqual(screenshot_calls[0]["ruler_mode"], "px")
            self.assertEqual(screenshot_calls[0]["ruler_bounds"], [200.0, 100.0, 600.0, 400.0])
            self.assertEqual(f.zoom_region.image_b64, "ZOOMED_RETINA")

            # 3) Mistaken {"type": "think", "value": true} inside actions normalizes to top-level self.think!
            async def _fake_act(*a, **kw):
                return {"actions": [{"type": "think", "value": True}, {"type": "wait", "ms": 200}]}

            f.precise.act = _fake_act  # type: ignore[assignment]
            f.request = "test"
            acts = await f._think("test", obs=obs)
            self.assertTrue(f.think)
            self.assertEqual(acts, [{"type": "wait", "ms": 200}])

            # 4) Calibrated far-field background chatter (rel_db <= -11 dB) does NOT freeze actuation,
            #    while foreground voice escalation (> -9.5 dB) freezes immediately!
            f.task_open = True
            f.request = "play chess"
            f.exec_task = asyncio.create_task(asyncio.sleep(5))
            try:
                f._fg_rms = 0.20  # calibrated foreground user loudness
                quiet_pcm = array.array("h", [int(0.03 * 32767)] * 400).tobytes()  # ~ -16.5 dB
                loud_pcm = array.array("h", [int(0.18 * 32767)] * 400).tobytes()   # ~ -0.9 dB
                for _ in range(4):
                    f.feed(quiet_pcm)
                f.partial("background conversation far away")
                self.assertTrue(f._soft_bg_speech)
                self.assertFalse(f._speech_frozen)
                self.assertTrue(f._audio_gate.is_set())

                # Foreground user speaks up -> immediately escalates and freezes actuation!
                for _ in range(4):
                    f.feed(loud_pcm)
                self.assertFalse(f._soft_bg_speech)
                self.assertTrue(f._speech_frozen)
                self.assertFalse(f._audio_gate.is_set())

                # Still routes final transcript to mid-task queue cleanly
                seen_v: list[str] = []

                async def _fake_cls(said, **kw):
                    seen_v.append(said)
                    return TurnVerdict(intent="BACKGROUND", addressed=False)

                f._classify_utterance = _fake_cls  # type: ignore[assignment]
                f.heard("just talking nearby")
                if f._midtask_worker:
                    await asyncio.wait_for(f._midtask_worker, timeout=2.0)
                self.assertEqual(seen_v, ["just talking nearby"])
                self.assertTrue(f._audio_gate.is_set())
            finally:
                f.exec_task.cancel()
                await asyncio.gather(f.exec_task, return_exceptions=True)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
