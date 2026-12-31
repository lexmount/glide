"""Unit & integration tests for Glide's full-duplex synthesis modules.

Run with:
    brain/.venv/bin/python -m unittest tests/test_synthesis.py -v
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))

from glide_brain import (  # noqa: E402
    audio_dsp,
    captions,
    clock,
    code_brain,
    config,
    controller,
    controller_worker,
    gemini_live,
    instant,
    interruption,
    memory,
    places,
    realtime,
    reflex,
    ring,
    zoom,
)

try:
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402

    HAS_CV = True
except ImportError:
    HAS_CV = False


class TestClockAndTelemetry(unittest.TestCase):
    def test_six_clock_summary(self):
        with tempfile.TemporaryDirectory() as d:
            c = clock.SessionClock()
            tl = clock.TelemetryLog(Path(d) / "t.jsonl")
            t0 = c.now()
            tl.record_action(clock.ActionTiming(turn=1, index=0, command="click", frame_t=t0, dispatched_t=t0 + 0.0425))
            tl.record_action(clock.ActionTiming(turn=1, index=1, command="key", frame_t=t0 + 0.05, dispatched_t=t0 + 0.0625))
            s = tl.summary()
            self.assertEqual(s["actions"], 2)
            self.assertTrue((Path(d) / "t.jsonl").is_file())


class TestInstantCommands(unittest.TestCase):
    def test_bilingual_matches(self):
        self.assertEqual(instant.match_instant("scroll down 3")[0], {"op": "scroll", "dy": -3})
        self.assertEqual(instant.match_instant("向下滚动")[0], {"op": "scroll", "dy": -5})
        self.assertEqual(instant.match_instant("next tab")[0], {"op": "key", "combo": "ctrl+tab"})
        self.assertEqual(instant.match_instant("撤销", platform="darwin")[0], {"op": "key", "combo": "cmd+z"})
        self.assertEqual(instant.match_instant("undo", platform="linux")[0], {"op": "key", "combo": "ctrl+z"})
        self.assertEqual(instant.match_instant("reload")[0]["op"], "key")

    def test_rejects_complex_and_destructive(self):
        self.assertIsNone(instant.match_instant("scroll down and click submit"))
        self.assertIsNone(instant.match_instant("write a poem"))
        self.assertIsNone(instant.match_instant("press cmd+q"))
        self.assertIsNone(instant.match_instant("press alt+f4"))


class TestSelectiveInterruption(unittest.TestCase):
    def test_direct_stops(self):
        for s in ("stop", "Stop now!", "hold on", "wait a sec", "停", "停下", "别动", "算了"):
            self.assertEqual(interruption.classify_utterance(s), "stop", s)

    def test_false_positive_immunity(self):
        # Negated stops, reported speech, other addressees, backchannels, and echo MUST be ignored!
        for s in (
            "don't stop",
            "do not stop clicking",
            "keep going",
            "别停，继续",
            "he said stop right there",
            'the sign says "stop"',
            "Hey Alex, stop doing that",
            "Sarah wait for me",
            "Next stop, Central Park.",
            "He said, the word, stop.",
            "uh-huh",
            "mm-hm",
            "嗯嗯",
            "好的",
        ):
            self.assertEqual(interruption.classify_utterance(s), "ignore", s)

        # Dynamic persona name extraction & recognition
        names = interruption.extract_agent_names("Your name is Nova. Only respond to orders addressed to Nova.")
        self.assertIn("nova", names)
        self.assertEqual(interruption.classify_utterance("Nova, please stop now.", agent_names=names), "stop")
        self.assertEqual(interruption.classify_utterance("Sam, stop, you're blocking the camera.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("Nova, don't stop. Keep printing.", agent_names=names), "ignore")

    def test_echo_and_redirect(self):
        self.assertEqual(
            interruption.classify_utterance("已完成文件保存", last_spoken="我已经帮你已完成文件保存了"),
            "ignore",
        )
        self.assertEqual(interruption.classify_utterance("actually switch to red"), "redirect")
        self.assertEqual(interruption.classify_utterance("不对，改成蓝色的那个"), "redirect")
        self.assertEqual(interruption.classify_utterance("click the top left button"), "command")


class TestAudioDSP(unittest.TestCase):
    def test_note_detector_pitch_intervals_and_bpm(self):
        nd = audio_dsp.NoteDetector()
        # Feed 4 clean quarter notes at 120 BPM (0.5s apart): A4 (440), C5 (523.25), E5 (659.25), A5 (880)
        freqs = [(0.50, 440.0), (1.00, 523.25), (1.50, 659.25), (2.00, 880.0)]
        events = []
        for onset, hz in freqs:
            events.append({"kind": "sound", "t": onset, "hz": hz, "rms": 0.15})
            events.append({"kind": "sound", "t": onset + 0.03, "hz": hz, "rms": 0.14})
        notes = nd.read(events)
        self.assertEqual([n["note"] for n in notes], ["A4", "C5", "E5", "A5"])
        self.assertEqual(nd.intervals(), [3, 4, 5])
        self.assertAlmostEqual(nd.bpm(), 120.0, delta=2.0)

        # Legato melody (constant RMS, 35 ms hop, pitch jumps without silent gap)
        nd2 = audio_dsp.NoteDetector()
        legato = [
            {"kind": "sound", "t": 1.00, "hz": 659.25, "rms": 0.12},
            {"kind": "sound", "t": 1.035, "hz": 659.25, "rms": 0.12},
            {"kind": "sound", "t": 1.14, "hz": 493.88, "rms": 0.12},
            {"kind": "sound", "t": 1.175, "hz": 493.88, "rms": 0.12},
            {"kind": "sound", "t": 1.28, "hz": 415.30, "rms": 0.12},
            {"kind": "sound", "t": 1.315, "hz": 415.30, "rms": 0.12},
        ]
        got = nd2.read(legato)
        self.assertEqual([n["note"] for n in got], ["E5", "B4", "G#4"])

    def test_audio_feed_reader_live_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.jsonl"
            p.write_text("", encoding="utf-8")
            reader = audio_dsp.AudioFeedReader(p, live=False)
            with p.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"kind": "speech", "t": 1.2, "text": "click the", "final": False}) + "\n")
                fp.write(json.dumps({"kind": "speech", "t": 1.2, "text": "click the blue cup", "final": True}) + "\n")
                fp.write(json.dumps({"kind": "sound", "t": 2.0, "hz": 440.0, "rms": 0.2}) + "\n")
                fp.write(json.dumps({"kind": "sound", "t": 2.03, "hz": 440.0, "rms": 0.18}) + "\n")
            self.assertTrue(reader.ready())
            evs = reader.read()
            self.assertEqual(len(evs), 4)
            self.assertEqual(len(reader.recent_speech()), 1)
            self.assertEqual(reader.recent_speech()[0]["text"], "click the blue cup")
            self.assertIn("A4", reader.summary())

    @unittest.skipUnless(HAS_CV, "requires numpy")
    def test_pcm16_spectrum_sine(self):
        sr = 16000
        t = np.arange(1024) / sr
        sig = (0.5 * np.sin(2 * math.pi * 440.0 * t) * 32767).astype("<i2")
        res = audio_dsp.pcm16_spectrum(sig.tobytes(), sr)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["hz"], 440.0, delta=5.0)


class TestMemoryHistoryStore(unittest.TestCase):
    def test_ledger_and_recall(self):
        with tempfile.TemporaryDirectory() as d:
            hs = memory.HistoryStore(Path(d) / "hist", max_entries=100, max_images=2)
            fake_jpg = base64.b64encode(b"\xff\xd8\xff\xd9").decode()
            hs.add("obs", "Initial Legend: Red=North, Blue=South", image_b64=fake_jpg)
            hs.add("speech", "First deliver to zone A")
            hs.add("obs", "Map screen 2", image_b64=fake_jpg)
            hs.add("obs", "Map screen 3", image_b64=fake_jpg)  # evicts #1 from RAM, still on disk!
            hs.add("speech", "Actually change delivery to zone B")
            ledger = hs.ledger()
            self.assertIn("zone A", ledger)
            self.assertIn("zone B", ledger)

            rec_speech = hs.recall("all_speech")
            self.assertEqual(len(rec_speech.lines), 2)

            rec_start = hs.recall("start")
            self.assertTrue(any("Legend" in ln for ln in rec_start.lines))
            self.assertGreaterEqual(len(rec_start.images), 1)

            rec_kw = hs.recall("Legend")
            self.assertEqual(len(rec_kw.lines), 1)
            self.assertEqual(len(rec_kw.images), 1)


class TestCodeBrainAndSandboxing(unittest.TestCase):
    def test_run_solve_pure_math_and_bfs(self):
        code = (
            "from collections import deque\n"
            "q = deque([(0, 0)])\n"
            "seen = {0}\n"
            "while q:\n"
            "    x, d = q.popleft()\n"
            "    if x == 7:\n"
            "        print(f'steps={d}')\n"
            "        break\n"
            "    for nx in (x + 1, x * 2):\n"
            "        if nx <= 10 and nx not in seen:\n"
            "            seen.add(nx); q.append((nx, d + 1))\n"
        )
        out = code_brain.run_solve(code)
        self.assertEqual(out, "steps=5")

    def test_run_solve_rejects_io_and_os(self):
        for bad in (
            "import os\nprint(os.listdir('.'))",
            "open('/etc/passwd').read()",
            "__import__('subprocess').run(['ls'])",
        ):
            with self.assertRaises(ValueError):
                code_brain.run_solve(bad)

    def test_controller_ast_validator(self):
        good = "def control(io):\n    rgb = io.frame()\n    io.click(10, 20)\n"
        controller_worker.validate_controller_ast(good)
        for bad in (
            "x = 1",  # missing control(io)
            "import os\ndef control(io): pass",
            "def control(io):\n    open('x', 'w')",
            "def control(io):\n    ().__class__.__bases__",
        ):
            with self.assertRaises(ValueError):
                controller_worker.validate_controller_ast(bad)


@unittest.skipUnless(HAS_CV, "requires numpy and cv2")
class TestVisionAndControllerSubprocess(unittest.IsolatedAsyncioTestCase):
    def test_frame_ring_and_diff_box(self):
        buf = ring.FrameRingBuffer(maxlen=16)
        f0 = np.zeros((240, 320, 3), dtype=np.uint8)
        f1 = f0.copy()
        f1[100:130, 140:180] = (255, 0, 0)
        buf.push(f0, mono_t=10.0, force=True)
        buf.push(f1, mono_t=10.5)
        latest = buf.latest()
        self.assertIsNotNone(latest)
        self.assertIsNotNone(latest.motion_box)
        self.assertGreater(latest.changed_frac, 0.01)
        near = buf.frames_around(10.05, offsets=(0.0,))
        self.assertEqual(near[0][1].mono_t, 10.0)

    def test_zoom_and_coordinate_mapping(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[200:300, 400:500] = (20, 200, 40)
        zr = zoom.make_zoom(img, [380, 180, 160, 160])
        self.assertTrue(len(zr.image_b64) > 100)
        sx, sy = zr.to_screen(zr.out_w / 2, zr.out_h / 2)
        self.assertAlmostEqual(sx, 460.0, delta=2.0)
        self.assertAlmostEqual(sy, 260.0, delta=2.0)

    def test_visual_diagnostics(self):
        f0 = np.zeros((240, 320, 3), dtype=np.uint8)
        f1 = f0.copy()
        f1[50:80, 100:140] = (10, 220, 30)
        diag = code_brain.visual_diagnostics([f0, f1])
        self.assertIn("320x240", diag)
        self.assertIn("rgb=(10, 220, 30)", diag)

    async def test_vision_controller_real_worker_and_off_limits(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            writer = ring.SharedFrameWriter(fpath, 320, 240)
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[100:130, 150:180] = (255, 20, 20)  # bright red target at (165, 115)
            frame[10:30, 260:310] = (20, 255, 20)  # green "Give up" button at (285, 20)
            writer.write(frame, time.time())

            class FakeX11In:
                def __init__(self):
                    self.cursor = (0.0, 0.0)
                    self.clicks = []
                    self.keys = []
                    self.released = False

                def move(self, x, y):
                    self.cursor = (x, y)

                def button(self, down, btn=1):
                    if down:
                        self.clicks.append((self.cursor[0], self.cursor[1], btn))

                def key_down(self, k):
                    self.keys.append(("down", k))

                def key_up(self, k):
                    self.keys.append(("up", k))

                def release_all(self):
                    self.released = True

            class FakeHands:
                def __init__(self):
                    self.input = FakeX11In()

            class FakeFront:
                def __init__(self):
                    self.hands = FakeHands()
                    self.t_last_act = 0.0

            front = FakeFront()
            code = (
                "def control(io):\n"
                "    import math\n"
                "    from collections import deque\n"
                "    q = deque([math.hypot(3, 4)])\n"
                "    rgb = io.frame(timeout=1.0)\n"
                "    reds = io.color_blobs(rgb, (255, 20, 20), tolerance=30, min_area=50)\n"
                "    if reds and q[0] == 5.0:\n"
                "        io.click(reds[0]['x'], reds[0]['y'])\n"
                "    # Also attempt clicking the off-limits green box:\n"
                "    io.click(285, 20)\n"
                "    io.key_down('space')\n"
                "    io.done('clicked target')\n"
            )
            ctrl = controller.VisionController(front, code, "click red blob", shared_frames_path=fpath, log=lambda m: None)
            ctrl.set_off_limits({("Button", "Give up", 0): [285.0, 20.0, 50.0, 20.0]})
            await asyncio.wait_for(ctrl.run(), timeout=8.0)
            writer.close()

            # Red blob click landed, green off-limits click was blocked, and release_all cleaned up space!
            self.assertEqual(len(front.hands.input.clicks), 1)
            cx, cy, _ = front.hands.input.clicks[0]
            self.assertAlmostEqual(cx, 165.0, delta=3.0)
            self.assertAlmostEqual(cy, 115.0, delta=3.0)
            self.assertEqual(ctrl.kept_off["Give up"], 1)
            self.assertTrue(front.hands.input.released)


class TestRealtimeSynthesisIntegration(unittest.IsolatedAsyncioTestCase):
    def _make_front(self, *, allow_shell=False, audio_feed_path=None):
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, verify=False)
        cfg["system2"]["allow_shell"] = allow_shell

        class FakeHands:
            async def observe(self, **k):
                return {"app": "Chrome", "window": "Game", "pid": 42, "elements": [
                    {"id": 1, "role": "Button", "name": "Give up", "x": 100, "y": 20, "w": 80, "h": 24},
                    {"id": 2, "role": "Button", "name": "Submit", "x": 300, "y": 400, "w": 80, "h": 24},
                ], "apps": ["Chrome"]}

            async def call(self, path, body=None):
                return {"pid": 42, "apps": ["Chrome"], "own_pid": 1}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text=None, steps=None):
                pass

            async def note(self, text):
                pass

        return captions.front(cfg, FakeHands(), lambda m: None, audio_feed_path=audio_feed_path)

    async def test_reflex_blocks_give_up_button(self):
        f = self._make_front()
        f.obs = await f.hands.observe()
        r = reflex.Reflex(f, f.cfg["reflex"], lambda m: None)
        r.rules({"do": "click targets", "use": ["click"]})
        self.assertEqual(r._named([100.0, 20.0]), "Give up")
        self.assertTrue(r._keep_off([100.0, 20.0]))
        self.assertEqual(r.stuck, 3)

    async def test_solve_recall_and_shell_gating(self):
        f = self._make_front(allow_shell=False)
        f.history_store.add("speech", "Secret code is 9421")
        seen_prompts = []
        plan = [
            [{"type": "solve", "code": "print(6 * 7)"}],
            [{"type": "recall", "query": "all_speech"}],
            [{"type": "shell", "cmd": "echo hi"}],
            [{"type": "done", "say": "42 and 9421"}],
        ]

        async def fake_act(system, text, image, **kwargs):
            seen_prompts.append(text)
            return {"actions": plan.pop(0)}

        f.precise.act = fake_act
        f.request = "compute and recall"
        finished, _ = await f._drive("compute and recall", 0)
        self.assertEqual(finished, "42 and 9421")
        # Prompt #2 sees solve output "42"; Prompt #3 sees recalled "9421"; Prompt #4 sees shell refused
        self.assertIn("42", seen_prompts[1])
        self.assertIn("9421", seen_prompts[2])
        self.assertIn("未启用 shell", seen_prompts[3])

        # With allow_shell=True, shell runs and prompt mentions shell action
        f2 = self._make_front(allow_shell=True)
        self.assertIn('"shell"', f2._drive_prompt())
        lbl, note, bad = await f2._drive_act({"type": "shell", "cmd": "echo glide_ok"})
        self.assertFalse(bad)
        self.assertIn("glide_ok", note)

    async def test_audio_feed_selective_stop_and_ignore(self):
        with tempfile.TemporaryDirectory() as d:
            feed = Path(d) / "events.jsonl"
            feed.write_text("", encoding="utf-8")
            f = self._make_front(audio_feed_path=feed)
            # Write false-positive stop ("don't stop") -> MUST NOT stop!
            with feed.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"kind": "speech", "t": 1.0, "text": "don't stop, keep going", "final": True}) + "\n")
                fp.write(json.dumps({"kind": "speech", "t": 2.0, "text": "Hey Alex, stop", "final": True}) + "\n")
            self.assertIsNone(f._poll_audio())
            self.assertFalse(f._audio_stopped)
            # Now write direct stop -> MUST halt immediately!
            with feed.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"kind": "speech", "t": 3.0, "text": "Stop now!", "final": True}) + "\n")
            self.assertEqual(f._poll_audio(), "stop")
            self.assertTrue(f._audio_stopped)

    def test_config_load_file_and_gemini_live_routing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eval.conf"
            p.write_text(
                '[providers.openai]\nbase_url = "https://gw.example/v1"\nkey = "TEST_K"\n'
                '[providers.google]\nbase_url = "https://generativelanguage.googleapis.com/v1beta/openai"\nkey = "TEST_G"\n'
                '[realtime]\nprovider = "google"\nmodel = "gemini-4-live"\n'
                '[system2]\nprovider = "openai"\nmodel = "gpt-6.3-astra"\nallow_shell = true\n',
                encoding="utf-8",
            )
            cfg = config.load_file(p)
            self.assertEqual(cfg["system2"]["base_url"], "https://gw.example/v1")
            self.assertTrue(cfg["system2"]["allow_shell"])
            self.assertTrue(gemini_live.is_gemini_live(cfg["realtime"]))
            f = captions.front(cfg, realtime.Hands(), lambda m: None)
            self.assertIsInstance(f, gemini_live.GeminiLiveFront)

    def test_places_zoom_scaling(self):
        shot = {"width": 1280, "height": 720, "pt_per_px": 1.0, "origin_x": 0, "origin_y": 0}
        act = places.to_pixels({"type": "zoom", "rect": [250, 500, 500, 250]}, shot)
        self.assertEqual(act["rect"], [320.0, 360.0, 640.0, 180.0])

    def test_parse_json_picks_first_real_plan_over_simulated_done(self):
        from glide_brain.llm import parse_json

        sim = '{"actions": [{"type": "click", "x": 100, "y": 200}]}\n{"actions": [{"type": "done", "say": "done"}]}'
        self.assertEqual(parse_json(sim), {"actions": [{"type": "click", "x": 100, "y": 200}]})
        # Still keeps upstream behavior when first object has empty actions.
        empty_first = '{"actions": []}{"actions": [{"type": "click", "id": 19}]}'
        self.assertEqual(parse_json(empty_first), {"actions": [{"type": "click", "id": 19}]})

    def test_track_blobs_crossing_melody_match_and_ruler(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(fpath, 400, 300)
            rgb = np.full((300, 400, 3), 240, dtype=np.uint8)
            w.write(rgb, 1.0)
            rd = ring.SharedFrameReader(fpath)
            io_obj = controller_worker.IO(rd)
            # Two objects moving toward each other and crossing cleanly via velocity prediction
            t0 = io_obj.track_blobs([], [{"x": 100, "y": 150, "area": 400}, {"x": 200, "y": 150, "area": 400}])
            id_left, id_right = t0[0]["id"], t0[1]["id"]
            t1 = io_obj.track_blobs(t0, [{"x": 130, "y": 150, "area": 400}, {"x": 170, "y": 150, "area": 400}])
            t2 = io_obj.track_blobs(t1, [{"x": 165, "y": 150, "area": 400}, {"x": 135, "y": 150, "area": 400}])
            by_id = {tr["id"]: tr["x"] for tr in t2}
            self.assertAlmostEqual(by_id[id_left], 165.0)
            self.assertAlmostEqual(by_id[id_right], 135.0)

            # Melody filtering (drops bass midi=40/52, quiet rms=0.01, and quiet same-pitch decay echo,
            # while KEEPING fast 0.11s different-pitch lead notes!) + transposition matching
            raw_notes = [
                {"t": 1.00, "midi": 40, "rms": 0.20},
                {"t": 1.05, "midi": 52, "rms": 0.04},
                {"t": 1.10, "midi": 64, "rms": 0.15},
                {"t": 1.25, "midi": 64, "rms": 0.06},  # same-pitch softer decay ghost within 0.24s -> drop
                {"t": 1.28, "midi": 66, "rms": 0.01},  # quiet noise -> drop
                {"t": 1.50, "midi": 67, "rms": 0.14},
                {"t": 1.61, "midi": 69, "rms": 0.13},  # fast 0.11s different-pitch note -> KEEP!
            ]
            mel = io_obj.melody_notes(raw_notes)
            self.assertEqual([n["midi"] for n in mel], [64, 67, 69])
            self.assertTrue(io_obj.match_melody([60, 66, 69, 71], mel, transpose=True))
            self.assertFalse(io_obj.match_melody([60, 66, 69, 71], mel, transpose=False))
            self.assertFalse(io_obj.match_melody([60, 66, 69, 72], mel, transpose=True))

            ruled = code_brain.annotate_ruler(rgb)
            self.assertEqual(ruled.shape, rgb.shape)
            self.assertGreater(int(np.abs(ruled.astype(int) - rgb.astype(int)).sum()), 0)
            rd.close()
            w.close()

    def test_recent_speech_and_notes_sync_live_without_audio_call(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            feed = Path(d) / "events.jsonl"
            feed.write_text("", encoding="utf-8")
            w = ring.SharedFrameWriter(fpath, 160, 120)
            w.write(np.zeros((120, 160, 3), dtype=np.uint8), 1.0)
            rd = ring.SharedFrameReader(fpath)
            io_obj = controller_worker.IO(rd, live_audio=True, audio_path=str(feed))
            # Append live speech after IO construction; recent_speech() MUST see it without calling io.audio(),
            # AND calling io.audio() afterwards must STILL receive the event!
            with feed.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"kind": "speech", "t": 10.0, "text": "Nova, please stop now.", "final": True}) + "\n")
            sp = io_obj.recent_speech(30.0)
            self.assertEqual(len(sp), 1)
            self.assertIn("Nova", sp[0]["text"])
            evs = io_obj.audio()
            self.assertEqual(len(evs), 1)
            rd.close()
            w.close()

    def test_extract_agent_names_as_persona_and_plural_words_stop(self):
        names = interruption.extract_agent_names(
            "You are Nova. Ignore quoted stop phrases, 'don't stop', and commands addressed to Sam."
        )
        self.assertIn("nova", names)
        self.assertNotIn("sam", names)
        self.assertEqual(interruption.classify_utterance("Nova, please stop now.", agent_names=names), "stop")
        self.assertEqual(interruption.classify_utterance("Sam, stop, you're blocking the camera.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("Sam stop.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("S stop.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("Please stop now.", agent_names=names), "stop")
        self.assertEqual(interruption.classify_utterance("He said, the words stop.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("Next stop, Central Park.", agent_names=names), "ignore")
        self.assertEqual(interruption.classify_utterance("Stop Central.", agent_names=names), "ignore")

    def test_v14_occlusion_coasting_actuator_check_and_decay_note_filter(self):
        # 1) Passive stub rejected by has_actuator_calls; real controller accepted
        stub = "def control(io):\n    try:\n        io.log('loading')\n    finally:\n        io.hold([])\n        io.up()\n"
        real = "def control(io):\n    io.press('space')\n"
        self.assertFalse(controller_worker.has_actuator_calls(stub))
        self.assertTrue(controller_worker.has_actuator_calls(real))

        # 2) Track blobs coast cleanly through a merged super-blob during a crossing
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(fpath, 400, 300)
            w.write(np.zeros((300, 400, 3), dtype=np.uint8), 1.0)
            rd = ring.SharedFrameReader(fpath)
            io_obj = controller_worker.IO(rd)
            t0 = io_obj.track_blobs([], [
                {"x": 100, "y": 150, "w": 40, "area": 1000},
                {"x": 200, "y": 150, "w": 40, "area": 1000},
                {"x": 320, "y": 150, "w": 40, "area": 1000},
            ])
            id_a, id_b = t0[0]["id"], t0[1]["id"]
            t1 = io_obj.track_blobs(t0, [
                {"x": 130, "y": 150, "w": 40, "area": 1000},
                {"x": 170, "y": 150, "w": 40, "area": 1000},
                {"x": 320, "y": 150, "w": 40, "area": 1000},
            ])
            # Overlap frame: blobs A and B merge into one 1.8x super-blob at x=150!
            t2 = io_obj.track_blobs(t1, [
                {"x": 150, "y": 150, "w": 75, "area": 1850},
                {"x": 320, "y": 150, "w": 40, "area": 1000},
            ])
            # Separated frame: A is now on right (185), B is on left (115)
            t3 = io_obj.track_blobs(t2, [
                {"x": 115, "y": 150, "w": 40, "area": 1000},
                {"x": 185, "y": 150, "w": 40, "area": 1000},
                {"x": 320, "y": 150, "w": 40, "area": 1000},
            ])
            by_id = {tr["id"]: tr["x"] for tr in t3}
            self.assertAlmostEqual(by_id[id_a], 185.0)
            self.assertAlmostEqual(by_id[id_b], 115.0)
            rd.close()
            w.close()

        # 3) Quiet decay ripple does NOT swallow the next real loud melody note 60ms later
        nd = audio_dsp.NoteDetector()
        evs = [
            {"kind": "sound", "t": 1.00, "hz": 493.9, "rms": 0.104},
            {"kind": "sound", "t": 1.02, "hz": 493.9, "rms": 0.100},
            {"kind": "sound", "t": 1.32, "hz": 493.9, "rms": 0.018},
            {"kind": "sound", "t": 1.35, "hz": 493.9, "rms": 0.028},  # quiet decay bounce (< 30% of peak)
            {"kind": "sound", "t": 1.37, "hz": 493.9, "rms": 0.027},
            {"kind": "sound", "t": 1.41, "hz": 659.3, "rms": 0.105},  # real E5 note 60ms later!
            {"kind": "sound", "t": 1.43, "hz": 659.3, "rms": 0.102},
        ]
        notes = nd.read(evs)
        self.assertEqual([n["midi"] for n in notes], [71, 76])

    def test_v16_find_text_light_and_dark_ui_words(self):
        import cv2

        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(fpath, 400, 200)
            # Dark UI banner with white words "Ready" and "Play" PLUS distractor solid bar & circle
            dark = np.full((200, 400, 3), 24, dtype=np.uint8)
            cv2.putText(dark, "Ready", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.putText(dark, "Play", (230, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (90, 240, 240), 2, cv2.LINE_AA)
            cv2.rectangle(dark, (20, 130), (140, 155), (245, 245, 245), -1)  # solid bar distractor
            cv2.circle(dark, (260, 145), 14, (245, 245, 245), -1)  # solid circle distractor
            w.write(dark, 1.0)
            rd = ring.SharedFrameReader(fpath)
            io_obj = controller_worker.IO(rd)
            hits = io_obj.find_text(dark, ["Ready", "Play", "Jump", "Crash", "Final", "Results"], box=(0, 30, 400, 170))
            found = {h["word"].lower(): h for h in hits}
            self.assertIn("ready", found)
            self.assertIn("play", found)
            self.assertNotIn("jump", found)
            self.assertNotIn("final", found)
            self.assertNotIn("results", found)
            self.assertAlmostEqual(found["ready"]["x"], 80.0, delta=25.0)
            self.assertAlmostEqual(found["play"]["x"], 260.0, delta=25.0)
            # Light card with dark word "Pick"
            light = np.full((200, 400, 3), 240, dtype=np.uint8)
            cv2.putText(light, "Pick", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
            hits2 = io_obj.find_text(light, ["Pick", "Watch", "Wait"], box=(100, 50, 300, 140))
            self.assertTrue(any(h["word"].lower() == "pick" for h in hits2))
            rd.close()
            w.close()

    async def test_v18_controller_nonblocking_ask_vlm_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            # High-entropy full-HD frame to guarantee large base64 payloads never hit asyncio's 64KB pipe limit!
            writer = ring.SharedFrameWriter(fpath, 1280, 800)
            rng = np.random.default_rng(7)
            rgb = rng.integers(0, 256, size=(800, 1280, 3), dtype=np.uint8)
            writer.write(rgb, 1.0)

            class FakeInput:
                def __init__(self):
                    self.keys = []
                    self.cursor = (0.0, 0.0)
                def move(self, x, y): self.cursor = (x, y)
                def button(self, down, b): pass
                def key_down(self, k): self.keys.append(k)
                def key_up(self, k): pass
                def release_all(self): pass

            class FakeChecker:
                async def quick_vision(self, prompt, image_b64, **kwargs):
                    return "3"

            class FakeFront:
                def __init__(self):
                    self.hands = type("H", (), {"input": FakeInput()})()
                    self.checker = FakeChecker()
                    self.vision = None
                    self.t_last_act = 0.0

            front = FakeFront()
            code = (
                "def control(io):\n"
                "    rgb = io.frame(timeout=1.0)\n"
                "    io.ask_vlm(rgb, 'which action?', tag='cue1')\n"
                "    deadline = time.monotonic() + 3.0\n"
                "    while time.monotonic() < deadline:\n"
                "        res = io.vlm_result('cue1')\n"
                "        if res and '3' in res['text']:\n"
                "            io.key_tap('3')\n"
                "            io.done('vlm ok')\n"
                "            return\n"
                "        io.sleep(0.02)\n"
            )
            ctrl = controller.VisionController(front, code, "vlm semantic eye test", shared_frames_path=fpath, log=lambda m: None)
            await asyncio.wait_for(ctrl.run(), timeout=6.0)
            writer.close()
            self.assertIn("3", front.hands.input.keys)

    async def test_focused_cell_click_no_change_proceeds_to_type(self):
        f = self._make_front()
        typed = []

        async def fake_drive_act(act):
            if act["type"] == "click":
                return "点击 位置 (723, 430)", "已执行，但画面没有任何变化：可能它本来就是这个状态", True
            if act["type"] == "type":
                typed.append(act["text"])
                return "输入", "已输入", False
            return "ok", "ok", False

        f._drive_act = fake_drive_act
        plan = [
            [{"type": "click", "x": 723, "y": 430}, {"type": "type", "text": "6492\t229"}, {"type": "done", "say": "filled"}],
        ]

        async def fake_act(system, text, image, **kwargs):
            return {"actions": plan.pop(0)}

        f.precise.act = fake_act
        f.request = "fill spreadsheet"
        res, _ = await f._drive("fill spreadsheet", 0)
        self.assertEqual(res, "filled")
        self.assertEqual(typed, ["6492\t229"])

    def test_v23_full_occlusion_tracking_melody_matcher_and_pastel_diag(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(fpath, 1280, 720)
            rgb = np.full((720, 1280, 3), 24, dtype=np.uint8)
            # Top header badge + pastel lavender card (S~35, V~235)
            rgb[15:55, 30:170] = (230, 230, 240)
            rgb[240:340, 200:460] = (210, 200, 240)
            w.write(rgb, 1.0)
            diag = code_brain.visual_diagnostics([rgb])
            self.assertIn("Top header bar (y<85)", diag)
            self.assertIn("pastel/tinted HSV clusters", diag)

            rd = ring.SharedFrameReader(fpath)
            io_obj = controller_worker.IO(rd)

            # 1) 7 objects performing 6 curved swaps WITH 1.0x full occlusion (NOT oversized!)
            xs = [220.0 + i * 130.0 for i in range(7)]
            ys = [400.0] * 7
            blobs0 = [{"x": xs[i], "y": ys[i], "w": 60, "h": 80, "area": 4200} for i in range(7)]
            tracks = io_obj.track_blobs([], blobs0)
            target_idx = 2
            target_id = tracks[target_idx]["id"]
            order = list(range(7))  # tracks[slot] -> original object index
            swaps = [(2, 3), (3, 1), (1, 5), (5, 0), (0, 6), (6, 4)]
            for a, b in swaps:
                xa, xb = xs[a], xs[b]
                steps = 16
                for s in range(1, steps + 1):
                    frac = s / float(steps)
                    cur_x_a = xa + (xb - xa) * frac
                    cur_x_b = xb + (xa - xb) * frac
                    cur_y_a = 400.0 - 40.0 * math.sin(math.pi * frac)
                    cur_y_b = 400.0 + 40.0 * math.sin(math.pi * frac)
                    cur_blobs = []
                    # Simulate 1.0x complete 2D occlusion around midpoint (steps 7..9): only ONE 1.05x blob!
                    occluded = abs(cur_x_a - cur_x_b) < 42.0
                    for idx in range(7):
                        if idx == a:
                            cur_blobs.append({
                                "x": (cur_x_a + cur_x_b) / 2.0 if occluded else cur_x_a,
                                "y": 400.0 if occluded else cur_y_a,
                                "w": 64 if occluded else 60,
                                "h": 82 if occluded else 80,
                                "area": 4400 if occluded else 4200,
                            })
                        elif idx == b:
                            if not occluded:
                                cur_blobs.append({"x": cur_x_b, "y": cur_y_b, "w": 60, "h": 80, "area": 4200})
                        else:
                            cur_blobs.append({"x": xs[idx], "y": ys[idx], "w": 60, "h": 80, "area": 4200})
                    tracks = io_obj.track_blobs(tracks, cur_blobs, max_dist=160.0)
                    if s == 4:
                        self.assertGreater(max(tr["speed_s"] for tr in tracks), 65.0)
                order[a], order[b] = order[b], order[a]
            final_slot = order.index(target_idx)
            matched = min(tracks, key=lambda tr: abs(tr["x"] - xs[final_slot]))
            self.assertEqual(matched["id"], target_id)
            # Stationary ±0.5px jitter at 60 FPS must settle to speed_s < 15.0 within 10 frames!
            for frame_i in range(12):
                jit = 0.5 if frame_i % 2 == 0 else -0.5
                still_blobs = [{"x": xs[i] + jit, "y": ys[i], "w": 60, "h": 80, "area": 4200} for i in range(7)]
                tracks = io_obj.track_blobs(tracks, still_blobs, max_dist=160.0)
            self.assertLess(max(tr["speed_s"] for tr in tracks), 15.0)

            # 2) MelodyMatcher: instant arming on 5th note without waiting for silence gap,
            # multiple matches with cooldown, transposition after reset(length=7, transpose=True)!
            mm = io_obj.melody_matcher(length=5, transpose=False, gap_s=1.2, cooldown_s=0.9)
            ref5 = [64, 67, 69, 67, 71]
            t = 1.0
            for m in ref5:
                self.assertFalse(mm.update([{"t": t, "midi": m, "rms": 0.15}], now=t))
                t += 0.30
            self.assertTrue(mm.armed)
            # Immediate matching burst only 0.6s later (NO 1.2s pause needed!)
            t += 0.60
            fired = False
            for m in ref5:
                fired = mm.update([{"t": t, "midi": m, "rms": 0.15}], now=t) or fired
                t += 0.25
            self.assertTrue(fired)
            # Non-matching burst -> False
            t += 1.5
            fired2 = False
            for m in [64, 67, 70, 67, 71]:
                fired2 = mm.update([{"t": t, "midi": m, "rms": 0.15}], now=t) or fired2
                t += 0.25
            self.assertFalse(fired2)
            # Reset to 7-note transposed level (also test lookback_s recovery of early notes after silence gap!)
            mm.reset(length=7, transpose=True, lookback_s=0.0)
            self.assertFalse(mm.armed)
            ref7 = [60, 62, 64, 65, 67, 65, 64]
            t += 2.0
            for m in ref7:
                self.assertFalse(mm.update([{"t": t, "midi": m, "rms": 0.15}], now=t))
                t += 0.20
            self.assertTrue(mm.armed)
            # Transposed up by +3 semitones -> True!
            t += 1.1
            fired3 = False
            for m in [x + 3 for x in ref7]:
                fired3 = mm.update([{"t": t, "midi": m, "rms": 0.15}], now=t) or fired3
                t += 0.12
            self.assertTrue(fired3)

            # Reset with lookback_s=3.5 recovers early notes of new burst after >1.2s silence gap,
            # while ignoring stale old-level notes played 4s earlier during inter-level silence!
            mm.reset(length=5, transpose=False, lookback_s=3.5, now=t + 4.5)
            self.assertEqual(mm.ref, [])
            io_obj._notes.recent_notes.clear()
            io_obj._notes.recent_notes.extend([
                {"t": 50.0, "midi": 72, "rms": 0.15},  # old level note (3.0s before new burst)
                {"t": 53.0, "midi": 62, "rms": 0.15},  # new level note #1 played before VLM noticed!
                {"t": 53.3, "midi": 64, "rms": 0.15},  # new level note #2 played before VLM noticed!
            ])
            mm.reset(length=5, transpose=False, lookback_s=3.5, now=53.5)
            self.assertEqual([n["midi"] for n in mm.ref], [62, 64])
            self.assertFalse(mm.armed)
            for idx, m in enumerate((67, 69, 71)):
                mm.update([{"t": 53.6 + 0.3 * idx, "midi": m, "rms": 0.15}], now=53.6 + 0.3 * idx)
            self.assertTrue(mm.armed)
            self.assertEqual([n["midi"] for n in mm.ref], [62, 64, 67, 69, 71])
            rd.close()
            w.close()

    def test_hungarian_tracker_speed_and_upper_bar_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(p, 1280, 800)
            frame = np.full((800, 1280, 3), 24, dtype=np.uint8)
            # Draw two thin horizontal colored progress bars in upper stage band (y=200..208)
            frame[202:208, 356:576] = (90, 235, 170)   # mint green bar
            frame[202:208, 690:780] = (240, 200, 80)   # amber bar
            w.write(frame, 1.0)
            rd = ring.SharedFrameReader(p)
            io_obj = controller_worker.IO(rd)

            # 10 objects moving smoothly must track in < 10 ms total over 25 frames (O(n^3) Hungarian, never O(n!)!)
            xs = [120 + i * 110 for i in range(10)]
            tracks = io_obj.track_blobs([], [{"x": x, "y": 200, "w": 60, "h": 50, "area": 3000} for x in xs])
            orig_ids = [t["id"] for t in tracks]
            t0 = time.perf_counter()
            for step in range(1, 26):
                blobs = [{"x": x, "y": 200 + step * 8, "w": 60, "h": 50, "area": 3000} for x in xs]
                tracks = io_obj.track_blobs(tracks, blobs, max_dist=120.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 50.0)
            self.assertEqual([t["id"] for t in sorted(tracks, key=lambda q: q["x"])], orig_ids)

            diag = code_brain.visual_diagnostics([frame])
            self.assertIn("Upper stage thin colored horizontal bars", diag)
            self.assertIn("box=(356,202,576,208)", diag)

            # Motion-annotated ask_vlm(prev_rgb=...) draws magenta box around moving region
            import base64
            import cv2 as _cv2
            prev = np.full((800, 1280, 3), 30, dtype=np.uint8)
            cur = prev.copy()
            cur[300:360, 400:460] = (220, 180, 60)
            sent_cmds = []
            io_obj._send = lambda op, **kw: sent_cmds.append((op, kw))
            req_id = io_obj.ask_vlm(cur, "what moved?", box=(0, 0, 1280, 800), tag="m", prev_rgb=prev)
            self.assertEqual(req_id, 1)
            self.assertEqual(sent_cmds[0][0], "vlm_ask")
            dec = _cv2.imdecode(np.frombuffer(base64.b64decode(sent_cmds[0][1]["image"]), np.uint8), _cv2.IMREAD_COLOR)
            # BGR magenta has high B and R, low G around the moving box border
            mag = (dec[:, :, 0] > 180) & (dec[:, :, 2] > 180) & (dec[:, :, 1] < 80)
            self.assertGreater(int(mag.sum()), 20)
            rd.close()
            w.close()

    def test_v34_general_cv_primitives_and_scroll_compensated_vlm(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(p, 1280, 800)
            frame = np.full((800, 1280, 3), 24, dtype=np.uint8)
            w.write(frame, 1.0)
            rd = ring.SharedFrameReader(p)
            io_obj = controller_worker.IO(rd)

            # 1) io.row_sweep: local sparkle ignored, wide horizontal bar detected
            g0 = np.full((800, 1280), 20, dtype=np.uint8)
            g_spark = g0.copy()
            g_spark[578:585, 400:460] = 200  # small sparkle (<8% width)
            hit_s, frac_s, _ = io_obj.row_sweep(g0, g_spark, (212, 575, 1067, 587), col_frac=0.22)
            self.assertFalse(hit_s)
            self.assertLess(frac_s, 0.15)
            g_bar = g0.copy()
            g_bar[580:582, 230:1040] = 90    # translucent wide horizontal timing line
            hit_b, frac_b, py = io_obj.row_sweep(g0, g_bar, (212, 575, 1067, 587), col_frac=0.22)
            self.assertTrue(hit_b)
            self.assertGreater(frac_b, 0.85)
            self.assertIn(py, (580, 581))
            # Duplicate 60Hz frame (prev == cur == g_bar) MUST still report hit=True (no double-fire flicker!)
            hit_dup, _, _ = io_obj.row_sweep(g_bar, g_bar, (212, 575, 1067, 587), col_frac=0.22)
            self.assertTrue(hit_dup)

            # 2) io.horizontal_bars: single centered progress bar growing past W//2 MUST stay slot=0!
            hb = np.full((800, 1280, 3), 24, dtype=np.uint8)
            hb[202:209, 520:760] = (80, 235, 170)  # centered green bar straddling x=640 (cx=640!)
            bars1 = io_obj.horizontal_bars(hb, (30, 110, 1250, 260))
            self.assertEqual(len(bars1), 1)
            self.assertEqual(bars1[0]["slot"], 0)
            self.assertEqual(bars1[0]["color"], "green")
            # Two side-by-side bars separated by >200px MUST split into slot=0 and slot=1!
            hb2 = np.full((800, 1280, 3), 24, dtype=np.uint8)
            hb2[202:209, 320:460] = (240, 195, 70)
            hb2[202:209, 691:890] = (80, 235, 170)
            bars2 = io_obj.horizontal_bars(hb2, (30, 110, 1250, 260))
            self.assertEqual([(b["slot"], b["color"]) for b in bars2], [(0, "amber"), (1, "green")])
            # When left bar disappears leaving ONLY right bar (left=691 > W*0.50), it MUST stay slot=1!
            hb3 = np.full((800, 1280, 3), 24, dtype=np.uint8)
            hb3[202:209, 691:709] = (240, 195, 70)  # narrow 18px early Ready bar on right!
            bars3 = io_obj.horizontal_bars(hb3, (300, 185, 975, 225), min_w=14)
            self.assertEqual([(b["slot"], b["color"]) for b in bars3], [(1, "amber")])

            # 5) Scroll-compensated ask_vlm(prev_rgb=...): background pans left by 12px while a
            #    local object pops up -> magenta box highlights ONLY the local mover!
            bg0 = np.full((360, 640, 3), 35, dtype=np.uint8)
            for bx in range(40, 600, 90):
                bg0[80:340, bx : bx + 45] = (55, 45, 35)
                for wy in range(100, 300, 40):
                    bg0[wy : wy + 18, bx + 12 : bx + 28] = (190, 175, 110)
            bg1 = np.roll(bg0, -12, axis=1)
            bg1[:, -12:] = 35
            bg1[110:155, 290:335] = (200, 95, 45)  # local tilting pot!
            sent = []
            io_obj._send = lambda op, **kw: sent.append((op, kw))
            io_obj._vlm_last_ask.clear()
            io_obj.ask_vlm(bg1, "event?", box=(0, 0, 640, 360), tag="scroll", prev_rgb=bg0)
            self.assertEqual(len(sent), 1)
            dec = cv2.imdecode(np.frombuffer(base64.b64decode(sent[0][1]["image"]), np.uint8), cv2.IMREAD_COLOR)
            mag = (dec[:, :, 0] > 180) & (dec[:, :, 2] > 180) & (dec[:, :, 1] < 80)
            self.assertGreater(int(mag.sum()), 20)
            # Ensure magenta stays localized (never plastered over scrolled buildings!)
            self.assertLess(int(mag.sum()), 4000)

            rd.close()
            w.close()

    async def test_macos_vm_hands_pure_gui_protocol(self):
        from glide_brain import hands, macos_vm_hands

        img = np.full((2400, 3840, 3), (90, 60, 30), dtype=np.uint8)
        _, enc = cv2.imencode(".png", img)
        png_bytes = enc.tobytes()
        calls = []

        class FakeResp:
            def __init__(self, *, content=b"", data=None):
                self.content = content
                self._data = data or {}
                self.status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return self._data

        class FakeHTTP:
            async def get(self, path, timeout=None):
                calls.append(("GET", path))
                return FakeResp(content=png_bytes)

            async def post(self, path, json=None, timeout=None):
                calls.append(("POST", path, json))
                cmd = (json or {}).get("command") or []
                if len(cmd) >= 3 and "NSScreen" in cmd[2]:
                    out = {
                        "screen_w": 1920.0, "screen_h": 1200.0, "app": "Notes", "pid": 77,
                        "window": "All iCloud",
                        "elements": [{"id": 1, "role": "Button", "name": "New Note", "x": 120.0, "y": 80.0, "w": 30.0, "h": 24.0}],
                        "apps": ["Finder", "Notes", "Safari"], "read_ms": 42.0,
                    }
                    return FakeResp(data={"returncode": 0, "output": __import__("json").dumps(out), "error": ""})
                return FakeResp(data={"returncode": 0, "output": '{"ok": true}', "error": ""})

            async def aclose(self):
                return None

        h = hands.make_hands("macos_vm", server_url="http://127.0.0.1:5000")
        self.assertIsInstance(h, macos_vm_hands.MacOSVMHands)
        h.http = FakeHTTP()
        obs = await h.observe(screenshot=True, max_width=1280, quality=0.7)
        self.assertEqual(obs["app"], "Notes")
        self.assertEqual(obs["elements"][0]["name"], "New Note")
        self.assertEqual(obs["screenshot"]["width"], 1280)
        self.assertAlmostEqual(obs["screenshot"]["pt_per_px"], 1920.0 / 1280.0, delta=0.01)
        res = await h.act({"op": "click", "id": 1})
        self.assertTrue(res["ok"])
        # Verify strictly shell=False pure GUI invocation (never direct bash!)
        post_calls = [c[2] for c in calls if c[0] == "POST"]
        self.assertTrue(all(p.get("shell") is False for p in post_calls))
        grid = await h.call("/grid", {"cols": 64})
        self.assertEqual(grid["cols"], 64)
        await h.close()

    async def test_macos_controller_pt_scaling_click_and_drag(self):
        import base64

        acts = []
        img = np.full((600, 1000, 3), 40, dtype=np.uint8)
        _, enc = cv2.imencode(".jpg", img)
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        class FakeMacHands:
            async def call(self, path, payload=None):
                if path == "/screenshot":
                    return {"image": img_b64, "width": 1000, "height": 600, "pt_per_px": 1.5}
                return {"ok": True}

            async def act(self, body):
                acts.append(body)
                return {"ok": True}

        class FakeFront:
            def __init__(self):
                self.hands = FakeMacHands()
                self.t_last_act = 0.0

        front = FakeFront()
        code = (
            "def control(io):\n"
            "    io.frame(timeout=1.0)\n"
            "    io.click(100, 200)\n"
            "    io.drag([(100, 100), (200, 150)], seconds=0.04)\n"
            "    io.done('mac ok')\n"
        )
        ctrl = controller.VisionController(front, code, "mac scaling test", log=lambda m: None)
        await asyncio.wait_for(ctrl.run(), timeout=6.0)
        clicks = [a for a in acts if a.get("op") == "click"]
        drags = [a for a in acts if a.get("op") == "drag"]
        self.assertEqual(len(clicks), 1)
        self.assertAlmostEqual(clicks[0]["x"], 150.0, delta=1.0)
        self.assertAlmostEqual(clicks[0]["y"], 300.0, delta=1.0)
        self.assertEqual(len(drags), 1)
        self.assertAlmostEqual(drags[0]["path"][0][0], 150.0, delta=1.0)
        self.assertAlmostEqual(drags[0]["path"][-1][0], 300.0, delta=1.0)
        self.assertAlmostEqual(drags[0]["path"][-1][1], 225.0, delta=1.0)


class TestPR52ReviewFixes(unittest.IsolatedAsyncioTestCase):
    def test_solve_blocks_module_attribute_escapes_and_os_sandbox(self):
        # Exact PoCs from PR #52 review MUST be blocked at AST, proxy, AND OS-sandbox layers.
        for bad in (
            'print(json.codecs.builtins.open("/etc/passwd").read())',
            'print(json.codecs.sys.modules["os"].popen("echo hi").read())',
            'import re\nprint(re.sys.modules["os"].getcwd())',
        ):
            with self.assertRaises((ValueError, RuntimeError)):
                code_brain.run_solve(bad, timeout_s=1.5)

        # Even if AST validation were bypassed directly inside the child process,
        # the OS sandbox + proxy namespaces still block file reads and command execution.
        import subprocess
        cmd = code_brain._solve_cmd(1.5)
        for escape in (
            'print(json.codecs.builtins.open("/etc/passwd").read())',
            'print(getattr(json, "codecs"))',
        ):
            proc = subprocess.run(cmd, input=escape, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(proc.returncode, 0, escape)

    async def test_solve_kills_infinite_loop_and_preserves_parent_stdout(self):
        orig_stdout = sys.stdout
        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            await code_brain.run_solve_async("while True:\n    pass\n", timeout_s=0.4)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.5)
        self.assertIs(sys.stdout, orig_stdout)

    def test_interruption_everyday_sentences_from_review(self):
        # Continuation phrases with a task object MUST NOT be dropped as "ignore".
        for s in (
            "继续播放音乐",
            "帮我继续写完这篇文档",
            "go ahead and open Safari",
            "continue the download",
        ):
            self.assertEqual(interruption.classify_utterance(s), "command", s)
        self.assertEqual(interruption.classify_utterance("继续，把标题改成红色"), "redirect")

        # Bare continuation phrases MUST still be ignored.
        for s in ("继续", "继续吧", "接着做", "go ahead", "keep going", "continue", "别停"):
            self.assertEqual(interruption.classify_utterance(s), "ignore", s)

        # Task commands with stop/cancel + object MUST NOT halt Glide without a model.
        for s in (
            "取消订单",
            "取消勾选第二项",
            "把会议取消",
            "停止播放音乐",
            "cancel my meeting",
        ):
            self.assertEqual(interruption.classify_utterance(s), "command", s)

    async def test_drag_preserves_macos_hold_default(self):
        from glide_brain.hands import Hands

        sent_ops = []

        class FakeMacHands(Hands):
            def __init__(self):
                pass

            async def act(self, body):
                sent_ops.append(body)
                return {"ok": True}

        front = object.__new__(realtime.RealtimeFront)
        front.hands = FakeMacHands()
        front.shot = {"width": 1000, "height": 600, "pt_per_px": 1.0, "ox": 0.0, "oy": 0.0}
        front.obs = {"elements": []}
        front.last_point = None
        front.held = None
        front.steps = []
        front.notes = []
        front.precise = type("P", (), {"spec": {}})()
        front._point = lambda q: {"x": float(q["x"]), "y": float(q["y"])}

        async def _fake_perform(op, irreversible=False):
            sent_ops.append(op)
            return True, "ok", False

        front._perform = _fake_perform
        await front._drive_act({"type": "drag", "path": [[10, 20], [100, 120]]})
        self.assertEqual(len(sent_ops), 1)
        self.assertTrue(sent_ops[0]["hold"])
        await front._drive_act({"type": "drag", "path": [[10, 20], [100, 120]], "hold": False})
        self.assertFalse(sent_ops[1]["hold"])

    def test_instant_blocks_destructive_press_keys(self):
        for s in ("press delete", "press enter", "press return", "press backspace", "press cmd+delete", "press cmd+q", "press cmd+w"):
            self.assertIsNone(instant.match_instant(s), s)
        for s in ("press escape", "press space", "press tab", "press down"):
            self.assertIsNotNone(instant.match_instant(s), s)

    async def test_controller_worker_blocks_io_and_module_escapes(self):
        if not HAS_CV:
            self.skipTest("requires numpy and cv2")
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            w = ring.SharedFrameWriter(fpath, 160, 120)
            w.write(np.zeros((120, 160, 3), dtype=np.uint8), time.time())

            class FakeHands:
                async def act(self, body):
                    return {"ok": True}

            class FakeFront:
                def __init__(self):
                    self.hands = FakeHands()
                    self.t_last_act = 0.0

            code = (
                "def control(io):\n"
                "    io.frame(timeout=1.0)\n"
                "    errs = []\n"
                "    for fn in (\n"
                "        lambda: getattr(json, 'codecs'),\n"
                "        lambda: getattr(np, 'save'),\n"
                "        lambda: getattr(cv2, 'imwrite'),\n"
                "    ):\n"
                "        try:\n"
                "            fn()\n"
                "        except AttributeError:\n"
                "            errs.append('blocked')\n"
                "    io.log('blocked=' + str(len(errs)))\n"
                "    io.done('checked')\n"
            )
            ctrl = controller.VisionController(FakeFront(), code, "sandbox test", shared_frames_path=fpath, log=lambda m: None)
            await asyncio.wait_for(ctrl.run(), timeout=6.0)
            self.assertTrue(any("blocked=3" in ln for ln in ctrl.logs), list(ctrl.logs))
            w.close()

    async def test_paused_continue_reaches_model_without_set_aside(self):
        """When paused after user activity (set_aside is None), '继续'/'continue'/'go ahead' must reach the model."""
        for phrase in ("继续", "接着做", "continue", "go ahead"):
            front = object.__new__(realtime.RealtimeFront)
            front.obs_sig = "sig0"
            front.caption_at = 2.0
            front.t_speech_start = 1.0
            front.t_stop = 2.0
            front.last_said = ""
            front.asked = False
            front.set_aside = None
            front.turn = 1
            front.early_opened = set()
            front.outbox = asyncio.Queue()
            front.steps = []
            front.request = ""
            front.said = ""
            front.hint = ""
            front.untold = None
            front.by_voice = False
            front.meant = None
            front.recheck = False
            front.log = lambda m: None
            front.caption = lambda p=phrase: p
            front.pure_open = lambda s: None
            front._sig = lambda obs: "sig0"
            front._told = lambda extra="": extra
            front._judge = lambda s: None
            front._head_start = lambda: None

            async def _obs():
                return {"elements": []}

            statuses = []

            class FakeHands:
                async def status(self, state, text="", steps=None):
                    statuses.append((state, text))

            asked_model = []

            async def _ask_when_free():
                asked_model.append(phrase)

            front._observe_safely = _obs
            front.hands = FakeHands()
            front._ask_when_free = _ask_when_free

            await front._respond(None)
            self.assertEqual(asked_model, [phrase], f"paused phrase {phrase!r} was swallowed instead of reaching model")

        # Conversely, when a task IS actively running (`set_aside` populated), standalone "继续" resumes it without interrupting!
        front2 = object.__new__(realtime.RealtimeFront)
        front2.obs_sig = "sig0"
        front2.caption_at = 2.0
        front2.t_speech_start = 1.0
        front2.last_said = ""
        front2.asked = False
        front2.set_aside = {"request": "send report", "steps": []}
        front2.log = lambda m: None
        front2.caption = lambda: "继续"
        front2._sig = lambda obs: "sig0"
        front2._told = lambda: ""

        async def _obs2():
            return {"elements": []}

        picked = []

        async def _pick_up(told):
            picked.append(told)

        asked2 = []

        async def _ask2():
            asked2.append(True)

        front2._observe_safely = _obs2
        front2._pick_up = _pick_up
        front2._ask_when_free = _ask2
        await front2._respond(None)
        await front2.exec_task
        self.assertEqual(picked, [""])
        self.assertEqual(asked2, [])

    def test_solve_deny_default_blocks_glide_conf_and_parent_signal(self):
        import subprocess

        # 1. AST blocks generator-frame escapes
        for bad in (
            "g = (x for x in [1])\nprint(g.gi_frame.f_back)",
            "print(math.f_globals)",
        ):
            with self.assertRaises(ValueError):
                code_brain.run_solve(bad, timeout_s=1.0)

        # 2. Even if Python restrictions were bypassed completely, macOS (deny default) Seatbelt
        # blocks reading glide.conf (outside or inside an allowed dir), reading /Applications,
        # and sending signals to the parent brain process.
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            self.skipTest("macOS Seatbelt test")
        with tempfile.TemporaryDirectory() as d:
            conf_out = Path(d) / "glide.conf"
            conf_out.write_text("API_KEY=sk-secret\n", encoding="utf-8")
            allowed_dir = Path(d) / "pkg"
            allowed_dir.mkdir()
            conf_in = allowed_dir / "glide.conf"
            conf_in.write_text("API_KEY=sk-nested\n", encoding="utf-8")

            probe = (
                "import os, json\n"
                "res = {}\n"
                f"for k, fn in [('conf_out', lambda: open({str(conf_out)!r}).read()), "
                f"('conf_in', lambda: open({str(conf_in)!r}).read()), "
                "('apps', lambda: open('/Applications/Safari.app/Contents/Info.plist', 'rb').read(8)), "
                "('signal_parent', lambda: os.kill(os.getppid(), 0))]:\n"
                "    try:\n"
                "        fn()\n"
                "        res[k] = 'ESCAPED'\n"
                "    except PermissionError:\n"
                "        res[k] = 'BLOCKED'\n"
                "print(json.dumps(res))\n"
            )
            cmd = code_brain.macos_sandbox_cmd(
                [sys.executable, "-I", "-c", probe],
                allow_read_dirs=[str(allowed_dir)],
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(proc.stdout.strip())
            self.assertEqual(res["conf_out"], "BLOCKED")
            self.assertEqual(res["conf_in"], "BLOCKED")
            self.assertEqual(res["apps"], "BLOCKED")
            self.assertEqual(res["signal_parent"], "BLOCKED")

    def test_code_brain_prompt_is_general(self):
        prompt = code_brain.CONTROLLER_SYSTEM
        for forbidden in (
            "foley_0",
            "penguin",
            "terracotta flowerpot",
            "kx1=214",
            'bins = {"a":',
            "7-cup",
            "terrain_gaps",
            "ring_cursor",
        ):
            self.assertNotIn(forbidden, prompt)
        self.assertFalse(hasattr(controller_worker.IO, "terrain_gaps"))
        self.assertFalse(hasattr(controller_worker.IO, "ring_cursor"))

    async def test_llm_retry_bumps_max_output_tokens_on_cutoff(self):
        import os
        from glide_brain import llm

        os.environ["GLIDE_TEST_DUMMY_KEY"] = "sk-test"
        client = llm.LLM({
            "model": "test-model",
            "base_url": "http://127.0.0.1:1/v1",
            "api": "responses",
            "key": "GLIDE_TEST_DUMMY_KEY",
        })
        seen_limits = []

        async def fake_stream(body, started):
            started.set()
            seen_limits.append(body.get("max_output_tokens"))
            if len(seen_limits) == 1:
                return None, {}, "cut off: max_output_tokens", False
            return {"actions": [{"op": "done"}]}, {}, "", False

        client._stream = fake_stream
        out = await client.act("sys", "click ok", None, max_tokens=1500)
        self.assertEqual(out["actions"][0]["op"], "done")
        self.assertEqual(seen_limits[0], 1500)
        self.assertGreaterEqual(seen_limits[1], 4096)
        await client.http.aclose()

    def test_parse_json_recovers_dsml_invoke_blocks(self):
        from glide_brain.llm import parse_json

        dsml = (
            '<｜DSML｜function_calls>'
            '<｜DSML｜invoke name="click">'
            '<｜DSML｜parameter name="x" string="false">420</｜DSML｜parameter>'
            '<｜DSML｜parameter name="y" string="false">310</｜DSML｜parameter>'
            '<｜DSML｜parameter name="label" string="true">OK</｜DSML｜parameter>'
            '</｜DSML｜invoke>'
            '</｜DSML｜function_calls>'
        )
        self.assertEqual(
            parse_json(dsml),
            {"actions": [{"type": "click", "x": 420, "y": 310, "label": "OK"}]},
        )

        # Typed text with braces is kept inside the action rather than mistaken for the whole reply,
        # and leading/trailing spaces & line breaks are preserved when string="true".
        braced = (
            '<｜DSML｜invoke name="type">'
            '<｜DSML｜parameter name="text" string="true">{"a": 1}</｜DSML｜parameter>'
            '</｜DSML｜invoke>'
        )
        self.assertEqual(
            parse_json(braced),
            {"actions": [{"type": "type", "text": '{"a": 1}'}]},
        )

        ws_text = (
            '<｜DSML｜invoke name="type">'
            '<｜DSML｜parameter name="text" string="true">  line 1\nline 2\n</｜DSML｜parameter>'
            '</｜DSML｜invoke>'
        )
        self.assertEqual(
            parse_json(ws_text),
            {"actions": [{"type": "type", "text": "  line 1\nline 2\n"}]},
        )

        # All actions passed inside a single `actions` parameter are all preserved.
        wrapped = (
            '<｜DSML｜invoke name="plan">'
            '<｜DSML｜parameter name="actions" string="false">'
            '[{"type": "click", "x": 10, "y": 20}, {"type": "done", "say": "ok"}]'
            '</｜DSML｜parameter>'
            '</｜DSML｜invoke>'
        )
        self.assertEqual(
            parse_json(wrapped),
            {"actions": [{"type": "click", "x": 10, "y": 20}, {"type": "done", "say": "ok"}]},
        )

    def _make_front_with_s2(self):
        cfg = json.loads(json.dumps(config.DEFAULTS))
        cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, verify=False)
        cfg["system2"].update(allow_solve=True, allow_controller=True)
        cfg = config.at_providers(cfg)

        class FakeHands:
            async def observe(self, **k):
                return {"app": "Notepad", "window": "Untitled", "pid": 1, "elements": [], "apps": ["Notepad"]}

            async def call(self, path, body=None):
                return {"pid": 1, "apps": ["Notepad"], "own_pid": 1}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text=None, steps=None):
                pass

            async def note(self, text):
                pass

        return cfg, captions.front(cfg, FakeHands(), lambda m: None)

    async def test_no_os_sandbox_disables_solve_and_controller_on_windows_and_linux(self):
        from unittest import mock

        # 1. Pretend to be on Windows (no OS sandbox): allow_solve & allow_controller are forced off
        #    on RealtimeFront whatever the conf says, and their lines are omitted from _drive_prompt().
        with mock.patch.object(sys, "platform", "win32"):
            self.assertFalse(config.has_os_sandbox())
            self.assertFalse(code_brain.has_os_sandbox())
            cfg, f = self._make_front_with_s2()
            # Conf explicitly enabled both, yet RealtimeFront switches both off:
            self.assertTrue(cfg["system2"]["allow_solve"])
            self.assertTrue(cfg["system2"]["allow_controller"])
            self.assertFalse(f.system2_cfg["allow_solve"])
            self.assertFalse(f.system2_cfg["allow_controller"])
            prompt = f._drive_prompt()
            self.assertNotIn('{"type": "solve"', prompt)
            self.assertNotIn('{"type": "controller"', prompt)
            self.assertNotIn("controller", prompt)
            with self.assertRaises(RuntimeError):
                code_brain.run_solve("print(1 + 1)")
            with self.assertRaises(RuntimeError):
                await code_brain.run_solve_async("print(1 + 1)")
            with self.assertRaises(RuntimeError):
                controller.VisionController(f, "def control(io):\n    pass\n", "test")
            _, note, bad = await f._drive_act({"type": "solve", "code": "print(1 + 1)"})
            self.assertTrue(bad)
            self.assertIn("solve", note)
            acted, nxt = await f._run_controller("test", {"type": "controller", "goal": "test"})
            self.assertFalse(acted)
            self.assertIsNone(nxt)

        # 2. Pretend to be on Linux without pyseccomp: same fail-closed rule applies, and
        #    controller_worker._apply_seccomp fails closed instead of swallowing ImportError.
        with mock.patch.object(sys, "platform", "linux"), mock.patch.dict(sys.modules, {"pyseccomp": None}):
            self.assertFalse(config.has_os_sandbox())
            _, f_lin = self._make_front_with_s2()
            self.assertFalse(f_lin.system2_cfg["allow_solve"])
            self.assertFalse(f_lin.system2_cfg["allow_controller"])
            prompt_lin = f_lin._drive_prompt()
            self.assertNotIn('{"type": "solve"', prompt_lin)
            self.assertNotIn('{"type": "controller"', prompt_lin)
            with self.assertRaises(RuntimeError):
                code_brain.run_solve("print(1 + 1)")
            with self.assertRaises(ImportError):
                controller_worker._apply_seccomp()

        # 3. Pretend to be on macOS without /usr/bin/sandbox-exec: also fails closed.
        with mock.patch.object(sys, "platform", "darwin"), mock.patch.object(Path, "is_file", return_value=False):
            self.assertFalse(config.has_os_sandbox())

    async def test_missing_cv2_omits_zoom_and_controller_from_prompt(self):
        from unittest import mock

        with mock.patch.dict(sys.modules, {"cv2": None}):
            self.assertFalse(zoom.has_cv2())
            _, f = self._make_front_with_s2()
            prompt = f._drive_prompt()
            self.assertNotIn('{"type": "zoom"', prompt)
            self.assertNotIn('{"type": "controller"', prompt)
            self.assertNotIn("controller", prompt)
            if code_brain.has_os_sandbox():
                self.assertIn('{"type": "solve"', prompt)
            _, note, bad = await f._drive_act({"type": "zoom", "rect": [0, 0, 100, 100]})
            self.assertTrue(bad)
            self.assertIn("cv2", note)

    async def test_start_click_maps_non_zero_window_origin_across_backends(self):
        import base64
        import cv2

        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", blank)
        self.assertTrue(ok)
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        for label, shot_meta, spec_coords, start_click, exp_xy in (
            # macOS non-(0,0) window screenshot (e.g. Safari offset at (320, 140), Retina 1.25 pt/px)
            ("mac_window_pixels", {"origin_x": 320.0, "origin_y": 140.0, "pt_per_px": 1.25, "width": 640, "height": 480}, "", [200, 100], (570.0, 265.0)),
            # macOS non-(0,0) window with 0..1000 scaled coordinates
            ("mac_window_scaled", {"origin_x": 320.0, "origin_y": 140.0, "pt_per_px": 1.25, "width": 640, "height": 480}, "1000", [500, 500], (720.0, 440.0)),
            # Full-screen Linux/VM backend at origin (0, 0)
            ("fullscreen_linux_vm", {"origin_x": 0.0, "origin_y": 0.0, "pt_per_px": 1.0, "width": 1280, "height": 720}, "", [200, 100], (200.0, 100.0)),
        ):
            _, f = self._make_front_with_s2()
            f.precise.spec["coords"] = spec_coords
            f.shot = {**shot_meta, "image": img_b64}
            f.obs = {"app": "Safari", "window": "Test", "pid": 101, "elements": []}
            f.work_pid = 101
            acts_seen: list[dict] = []

            class OffsetHands:
                async def call(self, path, body=None):
                    if path == "/screenshot":
                        return {"image": img_b64, "width": 160, "height": 120, "origin_x": shot_meta["origin_x"], "origin_y": shot_meta["origin_y"], "pt_per_px": shot_meta["pt_per_px"]}
                    if path == "/front":
                        return {"pid": 101, "app": "Safari"}
                    return {"pid": 101, "apps": ["Safari"], "own_pid": 999}

                async def act(self, op):
                    acts_seen.append(dict(op))
                    return {"ok": True}

                async def status(self, state, text=None, steps=None):
                    pass

                async def note(self, text):
                    pass

            f.hands = OffsetHands()
            code = "def control(io):\n    io.sleep(0.45)\n    io.done('ok')\n"
            await f._run_controller("click start", {"type": "controller", "code": code, "start_click": start_click})
            clicks = [a for a in acts_seen if a.get("op") == "click"]
            self.assertEqual(len(clicks), 1, label)
            self.assertAlmostEqual(clicks[0]["x"], exp_xy[0], delta=1.0, msg=label)
            self.assertAlmostEqual(clicks[0]["y"], exp_xy[1], delta=1.0, msg=label)

    async def test_controller_right_click_offset_and_stops_when_front_app_changes(self):
        import base64
        import cv2

        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", blank)
        self.assertTrue(ok)
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        # 1. Verify right_click sends op="right" (NOT "right_click") AND applies non-(0,0) origin_x/origin_y + pt_per_px.
        acts_seen: list[dict] = []

        class MacOffsetHands:
            async def call(self, path, body=None):
                if path == "/screenshot":
                    return {"image": img_b64, "width": 160, "height": 120, "origin_x": 300.0, "origin_y": 120.0, "pt_per_px": 1.5}
                if path == "/front":
                    return {"pid": 101, "app": "Safari"}
                return {}

            async def act(self, op):
                acts_seen.append(dict(op))
                return {"ok": True}

        class FrontStub:
            def __init__(self, hands):
                self.hands = hands
                self.t_last_act = 0.0
                self.work_pid = 101
                self.own_pid = 999

        code = (
            "def control(io):\n"
            "    io.frame(timeout=1.0)\n"
            "    io.right_click(40, 20)\n"
            "    io.click(60, 30)\n"
            "    io.done('clicked')\n"
        )
        ctrl = controller.VisionController(FrontStub(MacOffsetHands()), code, "right click & click", log=lambda m: None)
        await asyncio.wait_for(ctrl.run(), timeout=8.0)

        ops = [a["op"] for a in acts_seen]
        self.assertNotIn("right_click", ops)
        rights = [a for a in acts_seen if a["op"] == "right"]
        clicks = [a for a in acts_seen if a["op"] == "click"]
        self.assertEqual(len(rights), 1)
        self.assertAlmostEqual(rights[0]["x"], 360.0, delta=0.5)
        self.assertAlmostEqual(rights[0]["y"], 150.0, delta=0.5)
        self.assertEqual(len(clicks), 1)
        self.assertAlmostEqual(clicks[0]["x"], 390.0, delta=0.5)
        self.assertAlmostEqual(clicks[0]["y"], 165.0, delta=0.5)

        # 2. Verify controller stops promptly when another app comes to the front (and never clicks the other app).
        front_state = {"pid": 101, "app": "Safari"}
        acts_after_switch: list[dict] = []
        switched = False

        class SwitchingHands:
            async def call(self, path, body=None):
                if path == "/screenshot":
                    return {"image": img_b64, "width": 160, "height": 120, "origin_x": 0.0, "origin_y": 0.0, "pt_per_px": 1.0}
                if path == "/front":
                    return dict(front_state)
                return {}

            async def act(self, op):
                nonlocal switched
                if switched and op.get("op") in ("click", "right", "drag", "type", "key", "scroll"):
                    acts_after_switch.append(dict(op))
                if op.get("op") == "click" and not switched:
                    # Simulate Chrome coming to front right after the first click
                    front_state.update(pid=202, app="Google Chrome")
                    switched = True
                return {"ok": True}

        loop_code = (
            "def control(io):\n"
            "    io.frame(timeout=1.0)\n"
            "    for _ in range(40):\n"
            "        io.click(50, 50)\n"
            "        io.sleep(0.05)\n"
        )
        ctrl2 = controller.VisionController(FrontStub(SwitchingHands()), loop_code, "looping clicker", log=lambda m: None)
        await asyncio.wait_for(ctrl2.run(), timeout=8.0)
        self.assertEqual(ctrl2.front_changed, "Google Chrome")
        self.assertEqual(acts_after_switch, [])
        self.assertEqual(ctrl2.stuck, 0)


if __name__ == "__main__":
    unittest.main()
