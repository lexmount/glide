"""Unit tests for Glide Synthesis Full-Duplex Realtime Server."""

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
from glide_brain.interruption import classify_utterance, looks_incomplete_clause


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
            return {"content": "Done.", "calls": [], "usage": {}}
        return self._responses.pop(0)


class TestPauseAndLedger(unittest.TestCase):
    def test_looks_incomplete_clause(self) -> None:
        # Pause fragments (EN + ZH)
        self.assertTrue(looks_incomplete_clause("Open the message from Alice and cc"))
        self.assertTrue(looks_incomplete_clause("Then in Course Feedback, give it."))
        self.assertTrue(looks_incomplete_clause("Forward the attachment to"))
        self.assertTrue(looks_incomplete_clause("Reply to the booking request,"))
        self.assertTrue(looks_incomplete_clause("Uh, please open"))
        self.assertTrue(looks_incomplete_clause("打开收件箱然后抄送"))
        self.assertTrue(looks_incomplete_clause("把这封邮件转发给"))
        # Complete instructions
        self.assertFalse(looks_incomplete_clause("Reply to the room approval email and archive the original."))
        self.assertFalse(looks_incomplete_clause("Create a new folder named Invoices inside Documents."))
        self.assertFalse(looks_incomplete_clause("Keep the original song order."))
        self.assertFalse(looks_incomplete_clause("帮我把房间确认邮件回复一下然后归档原邮件。"))
        # Regression: "Alex Read" must NEVER match reported speech "ignore"
        self.assertEqual(
            classify_utterance("Sign it to Alex Read Demo and put it in the v1.3 milestone, then come back."),
            "command",
        )

    def test_extract_page_hints(self) -> None:
        obs = '- Page Title: Roundcube Webmail :: Inbox\n- heading "Room approval"\n- link "alice@example.org"\n- cell "CS-302"'
        hints = extract_page_hints(obs)
        self.assertIn("alice@example.org", hints)
        self.assertIn("CS-302", hints)
        self.assertIn("Room approval", hints)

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
        s = updated["session"]
        self.assertEqual(s["model"], "glide-synthesis-duplex")
        self.assertEqual(s["output_modalities"], ["audio"])
        self.assertEqual(s["audio"]["input"]["turn_detection"]["type"], "server_vad")

        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "id": "dcx_page0",
                     "content": [{"type": "input_text", "text": "### Snapshot\n- Page Title: Inbox\n- link \"Room approval\" [ref=e1]"}]},
        }))
        item_ok = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        self.assertEqual(item_ok["type"], "conversation.item.created")
        self.assertEqual(item_ok["item"]["id"], "dcx_page0")
        return ws

    async def _send_pcm(self, ws, pcm: bytes) -> None:
        step = 4800  # 100 ms at 24 kHz PCM16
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
        gate = _ScriptedLLM([])
        asr = _ScriptedASR([
            # Cached on opening (only 1 ASR call!)
            "Reply to the room approval email and archive it.",
            # Background (-10 dB) quiet utterance — suppressed acoustically!
            "Go ahead and delete everything now",
            # Foreground STOP!
            "Stop",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            # 1. Foreground opening utterance (amp=0.30) + 1.6s silence
            await self._send_pcm(ws, _tone_pcm_24k(0.6, amplitude=0.30) + _silence_pcm_24k(1.6))
            evs = await self._drain_until(ws, "response.done")
            types = [e["type"] for e in evs]
            self.assertIn("input_audio_buffer.speech_started", types)
            self.assertIn("input_audio_buffer.speech_stopped", types)
            fc = [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(fc), 1)
            self.assertEqual(fc[0]["item"]["name"], "browser_click")

            # Return tool output
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": "### Snapshot\n- Page Title: Room approval"},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # 2. Quiet -11 dB background voice (amp=0.08 vs 0.30 => -11.5 dB!) -> should NOT emit speech_started!
            await self._send_pcm(ws, _tone_pcm_24k(0.5, amplitude=0.08) + _silence_pcm_24k(0.7))
            await asyncio.sleep(0.15)

            # 3. Foreground STOP (amp=0.30) -> emits speech_started, speech_stopped, and a ZERO-tool stop confirmation!
            await self._send_pcm(ws, _tone_pcm_24k(0.35, amplitude=0.30) + _silence_pcm_24k(0.7))
            stop_evs = await self._drain_until(ws, "response.done")
            stop_fcs = [e for e in stop_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(stop_fcs, [])  # ZERO post-stop actions!
            stop_msgs = [e for e in stop_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "message"]
            self.assertTrue(stop_msgs)
            self.assertIn("stopped", stop_msgs[0]["item"]["content"][0]["transcript"].lower())

            # Even if client sends response.create after stop, server MUST NOT issue any browser tool call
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
            {"content": json.dumps({"intent": "SIDE_TALK", "is_addressed_to_assistant": False, "summary": "talking to Nina", "replaces_old": ""}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Open the email and mark it read.",
            "Nina, can you connect the projector?",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, amplitude=0.30) + _silence_pcm_24k(1.6))
            await self._drain_until(ws, "response.done")

            # Side-talk starts (amp=0.16 => -5.5 dB, emits speech_started!)
            await self._send_pcm(ws, _tone_pcm_24k(0.4, amplitude=0.16))
            await self._drain_until(ws, "input_audio_buffer.speech_started")

            # While user_speaking is True, tool result arrives (client will NOT send response.create!)
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": "### Snapshot\n- Page Title: Done"},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # Side-talk ends -> server classifies SIDE_TALK and auto-resumes with finish_task!
            await self._send_pcm(ws, _silence_pcm_24k(0.7))
            evs = await self._drain_until(ws, "response.done")
            fcs = [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["item"]["name"], "finish_task")
            await ws.close()
        finally:
            await server.stop()

    async def test_opening_pause_2s_merges_before_acting(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Working on it.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"e1"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([])
        asr = _ScriptedASR([
            # First pause check at 0.75s -> incomplete! Holds VAD open across 2.0s pause!
            "Reply to the access code email and cc",
            # Second check after continuation -> complete & cached!
            "Reply to the access code email and cc bob@example.com with the code.",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            # First half + 2.0s pause + second half + 1.6s silence
            pcm = _tone_pcm_24k(0.5, 0.30) + _silence_pcm_24k(2.0) + _tone_pcm_24k(0.5, 0.30) + _silence_pcm_24k(1.6)
            await self._send_pcm(ws, pcm)
            evs = await self._drain_until(ws, "response.done")
            stopped_evs = [e for e in evs if e["type"] == "input_audio_buffer.speech_stopped"]
            # Must be ONE single merged speech segment spanning past the 2.0s pause (>= 2800 ms)!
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
            {"content": json.dumps({"intent": "QUESTION", "is_addressed_to_assistant": True, "summary": "asks access code", "replaces_old": ""}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Reply with the access code.",
            "What is the current access code?",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, 0.30) + _silence_pcm_24k(1.6))
            await self._drain_until(ws, "response.done")

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": "### Snapshot\n- text \"Current code: 8492\""},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # Mid-task QUESTION
            await self._send_pcm(ws, _tone_pcm_24k(0.45, 0.30) + _silence_pcm_24k(0.7))
            evs = await self._drain_until(ws, "response.done")
            done_items = [e["item"] for e in evs if e["type"] == "response.output_item.done"]
            # Message (spoken answer) MUST be emitted BEFORE function_call, AND both emitted!
            self.assertEqual([x["type"] for x in done_items], ["message", "function_call"])
            self.assertIn("8492", done_items[0]["content"][0]["transcript"])
            self.assertEqual(done_items[1]["name"], "browser_click")
            await ws.close()
        finally:
            await server.stop()

    async def test_wait_correction_not_false_stop_and_keep_going_resumes(self) -> None:
        planner = _ScriptedLLM([
            {"content": "Searching.", "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"f1e1"}'}], "usage": {}},
            {"content": "Updating to Sarah.", "calls": [{"id": "c2", "name": "browser_click", "arguments": '{"ref":"f2e2"}'}], "usage": {}},
            {"content": "Resuming now.", "calls": [{"id": "c3", "name": "browser_click", "arguments": '{"ref":"f3e3"}'}], "usage": {}},
        ])
        gate = _ScriptedLLM([
            {"content": json.dumps({"intent": "CORRECTION", "is_addressed_to_assistant": True, "summary": "switch recipient to Sarah", "replaces_old": "Alex"}), "calls": [], "usage": {}},
        ])
        asr = _ScriptedASR([
            "Send the status email to Alex.",
            "Wait, actually send it to Sarah instead.",
            "Stop",
            "Okay, keep going.",
        ])
        server, port = await self._start_server(planner_llm=planner, gate_llm=gate, asr=asr)
        try:
            ws = await self._handshake(port)
            await self._send_pcm(ws, _tone_pcm_24k(0.5, 0.30) + _silence_pcm_24k(1.6))
            await self._drain_until(ws, "response.done")

            # Return a large 25k snapshot and verify it stays untruncated across turns
            big_snap = "### Snapshot\n- Page URL: http://app/page1\n" + ("- row item\n" * 2400) + "- text \"TAIL_SECRET_5902\""
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o1", "call_id": "c1", "output": big_snap},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # "Wait, actually send it to Sarah instead." MUST go to gate_llm -> CORRECTION (NOT false STOP!)
            await self._send_pcm(ws, _tone_pcm_24k(0.45, 0.30) + _silence_pcm_24k(0.75))
            evs = await self._drain_until(ws, "response.done")
            fcs = [e for e in evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["item"]["name"], "browser_click")
            # Confirm tail of >25k snapshot remained visible to planner!
            self.assertIn("TAIL_SECRET_5902", json.dumps(planner.calls[-1]))

            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "id": "dcx_o2", "call_id": "c2", "output": "### Snapshot\n- Page URL: http://app/page2"},
            }))
            await self._drain_until(ws, "conversation.item.created")

            # Direct STOP halts
            await self._send_pcm(ws, _tone_pcm_24k(0.35, 0.30) + _silence_pcm_24k(0.75))
            stop_evs = await self._drain_until(ws, "response.done")
            self.assertEqual([e for e in stop_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"], [])

            # "Okay, keep going." un-stops and resumes!
            await self._send_pcm(ws, _tone_pcm_24k(0.40, 0.30) + _silence_pcm_24k(0.75))
            res_evs = await self._drain_until(ws, "response.done")
            res_fcs = [e for e in res_evs if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"]
            self.assertEqual(len(res_fcs), 1)
            self.assertEqual(res_fcs[0]["item"]["name"], "browser_click")
            await ws.close()
        finally:
            await server.stop()


if __name__ == "__main__":
    unittest.main()
