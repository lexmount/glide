"""Unit tests for Glide Synthesis Full-Duplex Realtime Server (zero-regex SemanticGate)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import unittest

import websockets

from glide_brain.duplex_server import (
    GlideDuplexServer,
    RequirementLedger,
    SpeechSynthesizer,
    extract_page_hints,
    rms_dbfs,
)


def _tone_pcm_24k(duration_s: float, amplitude: float = 0.25, freq: float = 300.0) -> bytes:
    n = int(round(duration_s * 24000))
    samples = [int(max(-32767, min(32767, amplitude * 32767.0 * math.sin(2.0 * math.pi * freq * i / 24000.0)))) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _silence_pcm_24k(duration_s: float) -> bytes:
    n = int(round(duration_s * 24000))
    return b"\x00\x00" * n


class _EnergyVAD:
    """Deterministic RMS-based VAD stub for fast offline WebSocket tests."""

    def __call__(self, window_16k) -> float:
        return 0.92 if rms_dbfs(window_16k) > -42.0 else 0.02


class _ScriptedASR:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls: int = 0

    async def transcribe(self, audio_16k, *, language: str = "en", initial_prompt: str = "") -> str:
        self.calls += 1
        if not self._texts:
            return ""
        return self._texts.pop(0)


class _ScriptedLLM:
    def __init__(self, responses: list[dict], delay_s: float = 0.0) -> None:
        self._responses = list(responses)
        self.delay_s = delay_s
        self.calls: list[list[dict]] = []

    async def close(self) -> None:
        pass

    async def complete(self, messages, *, tools=None, max_completion_tokens=1024, temperature=None, response_format=None):
        self.calls.append(messages)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if not self._responses:
            return {"content": '{"complete": true, "intent": "COMMAND", "addressed": true}', "calls": [], "usage": {}}
        return self._responses.pop(0)


class TestHintsAndLedger(unittest.TestCase):
    def test_extract_page_hints_zero_regex(self) -> None:
        obs = (
            "- Page Title: Roundcube Webmail :: Inbox\n"
            "- Page URL: http://localhost:26100/cedar-demo/workshop\n"
            '- heading "Room approval"\n'
            '- link "alice@example.org"\n'
            '- cell "CS-302"'
        )
        hints = extract_page_hints(obs)
        self.assertIn("alice@example.org", hints)
        self.assertIn("CS-302", hints)
        self.assertIn("Room approval", hints)
        self.assertIn("cedar-demo/workshop", hints)

    def test_requirement_ledger_updates(self) -> None:
        led = RequirementLedger()
        led.add_opening("Reply to Room approval and archive it.")
        led.add_update("CORRECTION", "Say Friday instead.", "Change reply text", replaces_old="original reply")
        led.add_update("QUESTION", "Is it sent yet?", "Progress question")
        led.record_action("browser_click", '{"ref":"e12"}', True, "- Page Title: Room approval")
        txt = led.format_for_planner("en")
        self.assertIn("CORRECTION", txt)
        self.assertIn("KEEP ALL OTHER UNCHANGED ORIGINAL REQUIREMENTS", txt)
        self.assertIn("PENDING QUESTION TO ANSWER ALOUD RIGHT NOW", txt)
        self.assertIn("browser_click", txt)
        led.mark_question_answered("Not yet, I'm typing the reply now.")
        self.assertIsNone(led.pending_question)


class TestDuplexServerProtocol(unittest.IsolatedAsyncioTestCase):
    async def _start_server(self, *, planner_llm, gate_llm, asr, api_key: str | None = "secret-test"):
        tts = SpeechSynthesizer(mode="fallback")
        server = GlideDuplexServer(
            host="127.0.0.1",
            port=0,
            model_name="glide-synthesis-duplex",
            api_key=api_key,
            planner_llm=planner_llm,
            gate_llm=gate_llm,
            asr=asr,
            tts=tts,
            vad_factory=_EnergyVAD,
        )
        await server.start()
        port = server._server.sockets[0].getsockname()[1]
        return server, port

    async def _handshake(self, port: int, api_key: str = "secret-test"):
        ws = await websockets.connect(
            f"ws://127.0.0.1:{port}/v1/realtime?model=glide-synthesis-duplex",
            additional_headers={"Authorization": f"Bearer {api_key}"},
        )
        created = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        self.assertEqual(created["type"], "session.created")
        self.assertEqual(created["session"]["model"], "glide-synthesis-duplex")

        tools = [
            {
                "type": "function",
                "name": "browser_click",
                "description": "Click an element",
                "parameters": {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]},
            },
            {
                "type": "function",
                "name": "finish_task",
                "description": "Finish the task",
                "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
            },
        ]
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": "You are the user's voice assistant.",
                "output_modalities": ["audio"],
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 24000},
                              "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True}},
                    "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"},
                },
                "tools": tools,
                "tool_choice": "auto",
            },
        }))
        updated = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        self.assertEqual(updated["type"], "session.updated")
        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "id": "dcx_page0",
                     "content": [{"type": "input_text", "text": '### Snapshot\n- Page Title: Inbox\n- link "Room approval" [ref=e1]'}]},
        }))
        item_ok = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        self.assertEqual(item_ok["type"], "conversation.item.created")
        return ws

    async def _send_pcm(self, ws, pcm: bytes) -> None:
        step = 4800
        for i in range(0, len(pcm), step):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm[i : i + step]).decode("ascii"),
            }))

    async def _drain_until(self, ws, target_type: str, timeout: float = 3.0) -> list[dict]:
        events = []
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            rem = max(0.05, deadline - asyncio.get_running_loop().time())
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=rem))
            events.append(ev)
            if ev.get("type") == target_type:
                return events
        self.fail(f"Did not receive {target_type}; got {[e.get('type') for e in events]}")

    async def test_opening_action_then_background_ignored_then_stop_halts(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Opening the message.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"e1"}'}], "usage": {}},
            {"content": "Continuing.", "calls": [{"id": "c2", "name": "browser_click", "arguments": '{"ref":"e2"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([
            # 1. Opening EOU check -> complete
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
            # 2. Mid-task STOP semantic classification -> STOP
            {"content": json.dumps({"intent": "STOP", "addressed": True, "complete": True, "summary": "user said stop", "replaces_old": ""}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Reply to the room approval email and archive it.",
            "Stop",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.6, amplitude=0.30) + _silence_pcm_24k(0.9))
            evs = await self._drain_until(ws, "response.done")
            fc = [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(fc), 1)
            self.assertEqual(fc[0]["item"]["name"], "browser_click")

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": "### Snapshot\n- Page Title: Room approval"},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # Quiet -11.5 dB background voice -> acoustically suppressed (zero speech_started, zero ASR/LLM!)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, amplitude=0.08) + _silence_pcm_24k(0.6))
            await asyncio.sleep(0.15)

            # Foreground STOP -> SemanticGate classifies STOP -> zero-tool stop ack!
            await self._send_pcm(ws, _tone_pcm_24k(0.35, amplitude=0.30) + _silence_pcm_24k(0.6))
            stop_evs = await self._drain_until(ws, "response.done")
            stop_fcs = [e for e in stop_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(stop_fcs, [])
            stop_msgs = [e for e in stop_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "message"]
            self.assertIn("stopped", stop_msgs[0]["item"]["content"][0]["transcript"].lower())

            await ws.send(json.dumps({"type": "response.create", "event_id": "dcx_rc_after_stop"}))
            after_evs = await self._drain_until(ws, "response.done")
            after_fcs = [e for e in after_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(after_fcs, [])
            await ws.close()
        finally:
            await server.stop()

    async def test_sidetalk_auto_resumes_pending_tool_result(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Clicking first.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"e1"}'}], "usage": {}},
            {"content": "Finishing.", "calls": [{"id": "c2", "name": "finish_task", "arguments": '{"answer":"done"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([
            # 1. Opening EOU
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
            # 2. Mid-task EOU on multi-word side-talk
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
            # 3. Mid-task SemanticGate classification -> SIDE_TALK
            {"content": json.dumps({"intent": "SIDE_TALK", "addressed": False, "complete": True, "summary": "talking to Nina", "replaces_old": ""}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Open the email and mark it read.",
            "Nina, can you connect the projector?",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, amplitude=0.30) + _silence_pcm_24k(0.9))
            await self._drain_until(ws, "response.done")

            await self._send_pcm(ws, _tone_pcm_24k(0.4, amplitude=0.16))
            await self._drain_until(ws, "input_audio_buffer.speech_started")

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": "### Snapshot\n- Page Title: Done"},
            }))
            await self._drain_until(ws, "conversation.item.created")

            await self._send_pcm(ws, _silence_pcm_24k(0.6))
            evs = await self._drain_until(ws, "response.done")
            fcs = [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["item"]["name"], "finish_task")
            await ws.close()
        finally:
            await server.stop()

    async def test_opening_pause_2s_merges_via_semantic_eou(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Working on it.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"e1"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([
            # Semantic EOU at 0.65s -> incomplete! Holds VAD open across 2.0s pause!
            {"content": json.dumps({"complete": False}), "calls": [], "usage": {}},
            # Semantic EOU after continuation -> complete!
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Reply to the access code email and cc",
            "Reply to the access code email and cc bob@example.com with the code.",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            pcm = _tone_pcm_24k(0.5, amplitude=0.30) + _silence_pcm_24k(2.0) + _tone_pcm_24k(0.5, amplitude=0.30) + _silence_pcm_24k(0.9)
            await self._send_pcm(ws, pcm)
            evs = await self._drain_until(ws, "response.done")
            stopped_evs = [e for e in evs if e["type"] == "input_audio_buffer.speech_stopped"]
            self.assertEqual(len(stopped_evs), 1)
            self.assertGreaterEqual(stopped_evs[0]["audio_end_ms"], 2800)
            self.assertEqual(len(planner.calls), 1)
            self.assertIn("bob@example.com", json.dumps(planner.calls[0]))
            await ws.close()
        finally:
            await server.stop()

    async def test_question_answers_aloud_first_and_continues_task(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Opening.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"e1"}'}], "usage": {}},
            {"content": "The current access code is 8492.", "calls": [{"id": "c2", "name": "browser_click", "arguments": '{"ref":"e9"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
            {"content": json.dumps({"complete": True}), "calls": [], "usage": {}},
            {"content": json.dumps({"intent": "QUESTION", "addressed": True, "complete": True, "summary": "asks access code", "replaces_old": ""}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Reply with the access code.",
            "What is the current access code?",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, amplitude=0.30) + _silence_pcm_24k(0.9))
            await self._drain_until(ws, "response.done")

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": '### Snapshot\n- text "Current code: 8492"'},
            }))
            await self._drain_until(ws, "conversation.item.created")

            await self._send_pcm(ws, _tone_pcm_24k(0.45, amplitude=0.30) + _silence_pcm_24k(0.6))
            evs = await self._drain_until(ws, "response.done")
            done_items = [e["item"] for e in evs if e["type"] == "response.output_item.done"]
            self.assertEqual([x["type"] for x in done_items], ["message", "function_call"])
            self.assertIn("8492", done_items[0]["content"][0]["transcript"])
            self.assertEqual(done_items[1]["name"], "browser_click")
            await ws.close()
        finally:
            await server.stop()


if __name__ == "__main__":
    unittest.main()
