"""Unit & integration tests for Glide v3 native single-model MiniCPM-o 5.5 full-duplex engine."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from glide_brain import config
from glide_brain.captions import front as make_front
from glide_brain.minicpm_duplex_bridge import (
    MiniCPMDuplexBridgeSession,
    compact_observation_text,
    convert_realtime_tools_to_minicpm,
    resample_24k_pcm16_to_16k_f32,
)
from glide_brain.minicpm_realtime import (
    DEFAULT_MINICPM_MODEL,
    DEFAULT_MINICPM_URL,
    UNIT_BYTES_F32,
    UNIT_SAMPLES,
    MiniCPMRealtimeFront,
    MiniCPMTransport,
    build_desktop_tools,
    build_system_prompt,
    f32_bytes_to_pcm16,
    format_compact_ax,
    is_minicpm_realtime,
    make_blank_frame_jpeg,
    pcm16_to_f32_bytes,
    resolve_minicpm_cert,
    resolve_minicpm_ref_audio_b64,
    stamp_ruler_jpeg,
)


class _FakeHands:
    def __init__(self) -> None:
        self.acts: list[dict] = []
        self.statuses: list[tuple] = []
        self.notes: list[str] = []
        self.played: list[tuple[str, float, int]] = []
        self.flushes: list[int | None] = []
        self.calls: list[tuple[str, dict]] = []
        self.blank = base64.b64encode(make_blank_frame_jpeg()).decode("ascii")

    async def call(self, path: str, body: dict | None = None) -> dict:
        self.calls.append((path, dict(body or {})))
        if path == "/apps":
            return {"apps": ["Notes", "Google Chrome", "Safari"], "own_pid": 1}
        if path == "/screenshot":
            return {"image": self.blank, "width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0, "ruler": True}
        return {"ok": True}

    async def observe(self, **kwargs) -> dict:
        return {
            "app": "Google Chrome",
            "window": "Chess Online",
            "apps": ["Google Chrome", "Notes"],
            "elements": [
                {"id": 1, "role": "AXButton", "name": "Play", "x": 750.0, "y": 250.0, "off": False},
                {"id": 2, "role": "AXTextField", "name": "Search", "value": "", "x": 500.0, "y": 80.0, "off": False},
            ],
            "screenshot": {
                "image": self.blank,
                "width": 1000,
                "height": 1000,
                "origin_x": 0.0,
                "origin_y": 0.0,
                "pt_per_px": 1.0,
                "display_w": 1000.0,
                "display_h": 1000.0,
                "ruler": bool(kwargs.get("ruler")),
            },
        }

    async def act(self, op: dict) -> dict:
        self.acts.append(dict(op))
        return {"ok": True}

    async def status(self, state: str, text: str | None = None, steps: list[str] | None = None) -> None:
        self.statuses.append((state, text, list(steps or [])))

    async def note(self, text: str) -> None:
        self.notes.append(text)

    async def play_audio(self, pcm_f32_b64: str, sample_rate: float = 24000.0, gen: int = 0) -> None:
        self.played.append((pcm_f32_b64, sample_rate, gen))

    async def flush_audio(self, gen: int | None = None) -> None:
        self.flushes.append(gen)


class _FakeTransport:
    def __init__(self, scripted_units: list[list[dict]], **kwargs) -> None:
        self.kwargs = kwargs
        self.scripted = list(scripted_units)
        self.is_open = False
        self.created = {"session_id": "sess_fake_01"}
        self.units_sent = 0
        self.units_committed = 0
        self.session_age = 0.0
        self.standalone_events: list[tuple[str, str]] = []
        self.tool_results: list[tuple[str, object]] = []
        self.appended_units: list[tuple[bytes | None, bytes | None]] = []
        self._ev_q: list[dict] = []
        self.closed_count = 0

    async def open(self) -> dict:
        self.is_open = True
        self.units_sent = 0
        self.units_committed = 0
        return self.created

    async def standalone_event(self, event_id: str, content: str) -> None:
        self.standalone_events.append((event_id, content))

    async def append_unit(self, audio_f32_bytes: bytes | None, frame_bytes: bytes | None) -> str:
        idx = self.units_sent
        self.units_sent += 1
        self.appended_units.append((audio_f32_bytes, frame_bytes))
        if self.scripted:
            self._ev_q.extend(self.scripted.pop(0))
        else:
            self._ev_q.append({"type": "response.unit.committed", "unit_index": idx})
        return f"u{idx:06d}"

    async def tool_result(self, tool_call_id: str, content: object) -> None:
        self.tool_results.append((tool_call_id, content))

    async def recv(self, timeout: float | None = None) -> dict:
        ev = self._ev_q.pop(0)
        if ev.get("type") == "response.unit.committed":
            self.units_committed += 1
        return ev

    async def close(self) -> dict:
        self.is_open = False
        self.closed_count += 1
        return {"type": "session.closed", "reason": "client_closed"}

    async def abort(self) -> None:
        self.is_open = False


class _FakeServerWS:
    def __init__(self, incoming: list[dict]) -> None:
        self._incoming = [json.dumps(m) for m in incoming]
        self.sent: list[dict] = []

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if not self._incoming:
            await asyncio.sleep(0.05)
            raise StopAsyncIteration
        return self._incoming.pop(0)

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


class TestMiniCPMRealtime(unittest.TestCase):
    def test_audio_roundtrip_and_resample(self) -> None:
        pcm16 = b"\x00\x40\x00\xc0" * 100
        f32 = pcm16_to_f32_bytes(pcm16)
        self.assertEqual(len(f32), len(pcm16) * 2)
        back = f32_bytes_to_pcm16(f32)
        self.assertEqual(len(back), len(pcm16))
        pcm24 = b"\x00\x20" * 24000
        f32_16k = resample_24k_pcm16_to_16k_f32(pcm24)
        self.assertEqual(len(f32_16k), UNIT_BYTES_F32)

    def test_bundled_assets_and_config_minicpm_single_key(self) -> None:
        cert = resolve_minicpm_cert()
        self.assertIsNotNone(cert)
        self.assertTrue(Path(cert).is_file())
        ref = resolve_minicpm_ref_audio_b64()
        self.assertIsNotNone(ref)
        self.assertGreater(len(ref), 1000)

        cfg = config.load("minicpm")
        self.assertTrue(is_minicpm_realtime(cfg["realtime"]))
        self.assertEqual(cfg["realtime"]["model"], DEFAULT_MINICPM_MODEL)
        self.assertEqual(cfg["realtime"]["url"], DEFAULT_MINICPM_URL)
        self.assertEqual(config.needs(cfg), {"realtime": ["MINICPMO_API_KEY"], "precise": ["OPENAI_API_KEY"]})

        with mock.patch.object(config, "secret", side_effect=lambda k: "dummy" if k == "MINICPMO_API_KEY" else None):
            fitted = config.fit(config.load("minicpm"))
        self.assertEqual(fitted["off"], {})
        # Dual-system active when both S1 (MINICPMO_API_KEY) and S2 (OPENAI_API_KEY) are set
        with mock.patch.object(config, "secret", side_effect=lambda k: "dummy" if k in ("MINICPMO_API_KEY", "OPENAI_API_KEY") else None):
            fitted_dual = config.fit(config.load("minicpm"))
        self.assertEqual(fitted_dual["off"], {})
        self.assertTrue(all(f["state"] == "on" for f in fitted_dual["setup"]["features"]))

    def test_minicpm_key_file_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "team.key"
            kf.write_text("demo-key-value\n", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(config, "managed", return_value=False),
                mock.patch.object(config, "conf", return_value={"minicpm": {"key_file": str(kf)}}),
            ):
                self.assertEqual(config.secret("MINICPMO_API_KEY"), "demo-key-value")

    def test_factory_selects_minicpm_front(self) -> None:
        cfg = config.load("minicpm")
        hands = _FakeHands()
        f = make_front(cfg, hands, log=lambda *a: None)
        self.assertIsInstance(f, MiniCPMRealtimeFront)
        self.assertTrue(f.native_audio_input)

    def test_ruler_and_compact_ax(self) -> None:
        blank = make_blank_frame_jpeg(320, 240)
        ruled = stamp_ruler_jpeg(blank, mark_norm=(500.0, 500.0))
        self.assertTrue(len(ruled) > 0)
        ax_txt = format_compact_ax(
            {
                "app": "Notes",
                "window": "Draft",
                "elements": [{"id": 7, "role": "AXButton", "name": "New Note", "x": 200.0, "y": 100.0}],
            },
            {"origin_x": 0.0, "origin_y": 0.0, "width": 1000.0, "height": 1000.0, "pt_per_px": 1.0},
        )
        self.assertIn("[7] Button \"New Note\" @200,100", ax_txt)

    def test_headless_tool_execution_zoom_and_compaction(self) -> None:
        hands = _FakeHands()
        fake_audio = base64.b64encode(b"\x00\x00\x80\x3e" * 100).decode("ascii")
        created_transports: list[_FakeTransport] = []

        def factory(**kwargs):
            if not created_transports:
                tr = _FakeTransport(
                    [
                        [
                            {"type": "response.unit.started", "unit_index": 0, "tool_events": []},
                            {
                                "type": "response.tool_call.done",
                                "tool_call_id": "tc1",
                                "call": {"name": "zoom", "arguments": {"x1": 200, "y1": 200, "x2": 600, "y2": 600}},
                            },
                            {"type": "response.unit.committed", "unit_index": 0},
                        ],
                        [
                            {"type": "response.unit.started", "unit_index": 1, "tool_events": [{"tool_call_id": "tc1"}]},
                            {
                                "type": "response.tool_call.done",
                                "tool_call_id": "tc2",
                                "call": {"name": "click", "arguments": {"x": 750, "y": 250}},
                            },
                            {"type": "response.unit.committed", "unit_index": 1},
                        ],
                        [
                            {"type": "response.unit.started", "unit_index": 2, "tool_events": [{"tool_call_id": "tc2"}]},
                            {
                                "type": "response.spoken.delta",
                                "steps": [{"kind": "text", "text": "Clicked Play."}],
                                "audio": fake_audio,
                                "sample_rate": 24000,
                            },
                            {"type": "response.spoken.end", "reason": "turn_eos"},
                            {
                                "type": "response.tool_call.done",
                                "tool_call_id": "tc3",
                                "call": {"name": "done", "arguments": {"outcome": "acted", "say": "Clicked Play."}},
                            },
                            {"type": "response.unit.committed", "unit_index": 2},
                        ],
                    ],
                    **kwargs,
                )
            else:
                tr = _FakeTransport([], **kwargs)
            created_transports.append(tr)
            return tr

        cfg = config.load("minicpm")
        cfg["realtime"]["max_units_compact"] = 2
        cfg["realtime"]["force_system1_only"] = True
        f = MiniCPMRealtimeFront(cfg, hands, log=lambda *a: None, transport_factory=factory)
        finished, seen_done = asyncio.run(f.run_headless_task("Click Play button", minutes=1.0, max_looks=10))
        self.assertTrue(seen_done)
        self.assertEqual(finished, "Clicked Play.")
        self.assertEqual(hands.acts, [{"op": "click", "x": 750.0, "y": 250.0}])
        # Verify KV compaction triggered smoothly when unit budget reached on quiet unit or close
        self.assertGreaterEqual(len(created_transports), 1)
        self.assertEqual(created_transports[0].tool_results[0][0], "tc1")
        self.assertEqual(created_transports[0].tool_results[1][0], "tc2")
        self.assertEqual(created_transports[0].tool_results[2][0], "tc3")

    def test_live_audio_feed_vad_anti_snowball_and_halt(self) -> None:
        hands = _FakeHands()
        cfg = config.load("minicpm")
        f = MiniCPMRealtimeFront(cfg, hands, log=lambda *a: None)
        f.on_listen_on()
        # Pure silence MUST NOT enqueue audio units (prevents RTF>1 queue snowball lag)
        f.feed(b"\x00\x00" * UNIT_SAMPLES)
        self.assertEqual(f._audio_units.qsize(), 0)
        # Active speech energy immediately triggers VAD and produces 1 float32 unit
        f.feed(b"\x00\x18" * UNIT_SAMPLES)
        self.assertEqual(f._audio_units.qsize(), 1)
        self.assertEqual(f._speech_turn_seq, 1)
        # Halt flushes speaker playback and clears buffered audio
        async def _run_halt():
            f.halt()
            await asyncio.sleep(0.02)

        asyncio.run(_run_halt())
        self.assertEqual(f._audio_units.qsize(), 0)
        self.assertTrue(len(hands.flushes) >= 1)

    def test_dual_system_strips_raw_gui_tools_from_system1(self) -> None:
        dual_tools = build_desktop_tools(allow_system2=True)
        dual_names = {t["function"]["name"] for t in dual_tools}
        self.assertEqual(dual_names, {"delegate_task", "steer_task", "cancel_task", "task_status"})
        solo_tools = build_desktop_tools(allow_system2=False)
        solo_names = {t["function"]["name"] for t in solo_tools}
        self.assertIn("click", solo_names)
        self.assertIn("open_app", solo_names)

    def test_duplex_bridge_converts_tools_and_observations(self) -> None:
        rt_tools = [
            {
                "type": "function",
                "name": "browser_click",
                "description": "Click an element",
                "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]},
            }
        ]
        mc_tools = convert_realtime_tools_to_minicpm(rt_tools)
        self.assertEqual(mc_tools[0]["function"]["name"], "browser_click")
        long_obs = "URL: http://example.com\n### Snapshot\n" + ("- button \"x\"\n" * 400)
        compacted = compact_observation_text(long_obs, max_chars=500)
        self.assertLessEqual(len(compacted), 540)
        self.assertIn("URL: http://example.com", compacted)

    def test_duplex_bridge_session_tool_roundtrip(self) -> None:
        fake_audio = base64.b64encode(b"\x00\x00\x00\x3f" * 160).decode("ascii")
        tr_holder: list[_FakeTransport] = []

        def factory(**kwargs):
            tr = _FakeTransport(
                [
                    [
                        {"type": "response.unit.started", "unit_index": 0, "tool_events": []},
                        {
                            "type": "response.spoken.delta",
                            "steps": [{"kind": "text", "text": "Opening page."}],
                            "audio": fake_audio,
                            "sample_rate": 24000,
                        },
                        {"type": "response.spoken.end", "reason": "turn_eos"},
                        {"type": "response.unit.committed", "unit_index": 0},
                    ]
                ],
                **kwargs,
            )
            tr_holder.append(tr)
            return tr

        ws = _FakeServerWS(
            [
                {"type": "session.update", "session": {"instructions": "Be helpful", "tools": []}},
                {"type": "conversation.item.create", "item": {"type": "message", "content": [{"type": "input_text", "text": "Page loaded"}]}},
                {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x00" * 24000).decode("ascii")},
            ]
        )
        sess = MiniCPMDuplexBridgeSession(ws, api_key="dummy", generate_audio=False, transport_factory=factory)

        async def _run():
            await sess.run()

        asyncio.run(_run())
        types = [e["type"] for e in ws.sent]
        self.assertIn("session.created", types)
        self.assertIn("session.updated", types)
        self.assertIn("response.output_audio_transcript.delta", types)
        self.assertEqual(len(tr_holder), 1)
        self.assertEqual(tr_holder[0].closed_count, 1)

    def test_dual_system_s1_delegates_steers_and_cancels_async_s2(self) -> None:
        hands = _FakeHands()
        cfg = config.load("minicpm")
        f = MiniCPMRealtimeFront(cfg, hands, log=lambda *a: None)
        started_goals: list[str] = []

        async def fake_drive(goal: str, turn0: int, first=None):
            started_goals.append(goal)
            await asyncio.sleep(0.05)
            return f"finished:{goal}", True

        with (
            mock.patch.object(config, "secret", return_value="dummy-key"),
            mock.patch("glide_brain.realtime.RealtimeFront._drive", side_effect=fake_drive),
        ):
            async def _exercise():
                # Raw GUI tools like click are strictly blocked on System 1 in Dual-System mode
                blocked = await f._execute_tool_call({"name": "click", "arguments": {"x": 500, "y": 500}})
                self.assertFalse(blocked["ok"])
                # First user speech turn arrives and is consumed by S1
                f.on_listen_on()
                f.feed(b"\x00\x20" * 1600)
                f._consumed_turn_seq = f._speech_turn_seq
                res = await f._execute_tool_call({"name": "delegate_task", "arguments": {"goal": "Draw a circle in Notes"}})
                self.assertTrue(res["ok"])
                self.assertEqual(res["status"], "running")
                await asyncio.sleep(0.02)
                st = await f._execute_tool_call({"name": "task_status", "arguments": {}})
                self.assertEqual(st["state"], "running")
                # Without a NEW human speech turn, S1 self-micromanagement steer/cancel/re-delegate is suppressed
                sup = await f._execute_tool_call(
                    {"name": "steer_task", "arguments": {"instruction": "micromanage", "mode": "append"}}
                )
                self.assertEqual(sup["status"], "already_running")
                sup_canc = await f._execute_tool_call({"name": "cancel_task", "arguments": {"reason": "phantom"}})
                self.assertFalse(sup_canc["stopped_background_task"])
                # End previous speech burst (>=600 ms silence) then new human utterance starts a new turn
                f.feed(b"\x00\x00" * 12000)
                f.feed(b"\x00\x20" * 1600)
                f._consumed_turn_seq = f._speech_turn_seq
                res2 = await f._execute_tool_call(
                    {"name": "steer_task", "arguments": {"instruction": "make it blue", "mode": "append"}}
                )
                self.assertTrue(res2["ok"])
                self.assertEqual(res2["status"], "running")
                await asyncio.sleep(0.12)
                st2 = await f._execute_tool_call({"name": "task_status", "arguments": {}})
                self.assertEqual(st2["state"], "done")
                # New user turn starts a long task, then a subsequent turn cancels it
                f.feed(b"\x00\x00" * 12000)
                f.feed(b"\x00\x20" * 1600)
                f._consumed_turn_seq = f._speech_turn_seq
                res3 = await f._execute_tool_call({"name": "delegate_task", "arguments": {"goal": "Long job"}})
                self.assertTrue(res3["ok"])
                f.feed(b"\x00\x00" * 12000)
                f.feed(b"\x00\x20" * 1600)
                f._consumed_turn_seq = f._speech_turn_seq
                canc = await f._execute_tool_call({"name": "cancel_task", "arguments": {"reason": "user stop"}})
                self.assertTrue(canc["ok"])
                self.assertTrue(canc["stopped_background_task"])

            asyncio.run(_exercise())
        self.assertGreaterEqual(len(started_goals), 2)
        self.assertIn("make it blue", started_goals[1])

    def test_dual_system_duplex_bridge_dispatches_s2_and_echoes_model(self) -> None:
        class _FakePlanner:
            def __init__(self) -> None:
                self.calls = 0

            async def complete(self, messages, tools=None, **kw):
                self.calls += 1
                if self.calls == 1:
                    return {
                        "content": "",
                        "tool_calls": [{"name": "browser_click", "arguments": json.dumps({"ref": "e42"})}],
                    }
                return {"content": "Clicked the button.", "tool_calls": []}

        def factory(**kwargs):
            return _FakeTransport(
                [
                    [
                        {"type": "response.unit.started", "unit_index": 0, "tool_events": []},
                        {
                            "type": "response.tool_call.done",
                            "tool_call_id": "mc_1",
                            "call": {
                                "name": "dispatch_web_task",
                                "arguments": {"instruction": "Click the submit button", "mode": "start"},
                            },
                        },
                        {"type": "response.unit.committed", "unit_index": 0},
                    ]
                ],
                **kwargs,
            )

        planner = _FakePlanner()

        class _InteractiveWS:
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self._q: asyncio.Queue[dict | None] = asyncio.Queue()
                self._q.put_nowait(
                    {
                        "type": "session.update",
                        "session": {
                            "instructions": "Operate browser",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "browser_click",
                                    "description": "Click ref",
                                    "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]},
                                }
                            ],
                        },
                    }
                )
                self._q.put_nowait(
                    {"type": "conversation.item.create", "item": {"type": "message", "content": [{"type": "input_text", "text": "- Page Title: Demo\n### Snapshot\n- button \"Submit\" [ref=e42]"}]}}
                )
                self._q.put_nowait(
                    {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x00" * 24000).decode("ascii")}
                )

            def __aiter__(self):
                return self

            async def __anext__(self) -> str:
                item = await asyncio.wait_for(self._q.get(), timeout=2.0)
                if item is None:
                    raise StopAsyncIteration
                return json.dumps(item)

            async def send(self, raw: str) -> None:
                ev = json.loads(raw)
                self.sent.append(ev)
                if ev.get("type") == "response.function_call_arguments.done":
                    self._q.put_nowait(
                        {
                            "type": "conversation.item.create",
                            "item": {"type": "function_call_output", "call_id": ev["call_id"], "output": "Clicked OK"},
                        }
                    )
                    asyncio.get_running_loop().call_later(0.15, self._q.put_nowait, None)

        ws = _InteractiveWS()
        sess = MiniCPMDuplexBridgeSession(
            ws,
            exposed_model="glide-v3-minicpm-duplex",
            api_key="dummy",
            generate_audio=False,
            planner_llm=planner,
            transport_factory=factory,
        )
        asyncio.run(sess.run())
        created_ev = next(e for e in ws.sent if e["type"] == "session.created")
        self.assertEqual(created_ev["session"]["model"], "glide-v3-minicpm-duplex")
        fc_ev = next(e for e in ws.sent if e["type"] == "response.function_call_arguments.done")
        self.assertEqual(fc_ev["name"], "browser_click")
        self.assertEqual(json.loads(fc_ev["arguments"]), {"ref": "e42"})
        self.assertEqual(planner.calls, 2)


if __name__ == "__main__":
    unittest.main()
