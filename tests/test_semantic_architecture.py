"""Architectural & semantic tests enforcing zero core-logic regexes in Glide."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))

from glide_brain import controller, lexicon, ring, semantic_gate, text_utils  # noqa: E402

try:
    import numpy as np  # noqa: E402

    HAS_CV = True
except ImportError:
    HAS_CV = False


class TestZeroCoreRegexGuard(unittest.TestCase):
    """Static AST & hygiene guards: zero regexes, zero CJK in production code, zero case overfitting."""

    def test_no_re_import_in_core_modules(self):
        brain_dir = Path(__file__).resolve().parent.parent / "brain" / "glide_brain"
        violations = []
        for py in sorted(brain_dir.glob("*.py")):
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in ("re", "regex") or alias.name.startswith(("re.", "regex.")):
                            violations.append(f"{py.name}:{node.lineno} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and (node.module or "") in ("re", "regex"):
                    violations.append(f"{py.name}:{node.lineno} imports from {node.module}")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "import " in node.value:
                    try:
                        inner = ast.parse(node.value)
                    except SyntaxError:
                        continue
                    for sub in ast.walk(inner):
                        if isinstance(sub, ast.Import) and any(a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")) for a in sub.names):
                            violations.append(f"{py.name}:{node.lineno} embedded script imports regex")
                        elif isinstance(sub, ast.ImportFrom) and (sub.module or "") in ("re", "regex"):
                            violations.append(f"{py.name}:{node.lineno} embedded script imports from regex")
        swift_dir = Path(__file__).resolve().parent.parent / "app" / "Sources" / "Glide"
        for sw in sorted(swift_dir.glob("*.swift")):
            txt = sw.read_text(encoding="utf-8")
            for forbidden_sw in ("NSRegularExpression", "Regex(", "Regex<", ".regularExpression"):
                if forbidden_sw in txt:
                    violations.append(f"{sw.name} uses Swift regex API {forbidden_sw!r}")
        self.assertEqual(violations, [], "Production modules must not use regexes: " + "; ".join(violations))

    def test_no_cjk_in_production_source(self):
        repo_root = Path(__file__).resolve().parent.parent
        targets = [
            *sorted((repo_root / "brain" / "glide_brain").glob("*.py")),
            *sorted((repo_root / "app" / "Sources" / "Glide").glob("*.swift")),
        ]

        def _is_cjk_or_fullwidth(ch: str) -> bool:
            o = ord(ch)
            return (
                0x3000 <= o <= 0x303F  # CJK symbols and punctuation
                or 0x3040 <= o <= 0x30FF  # Hiragana / Katakana
                or 0x3400 <= o <= 0x9FFF  # CJK Unified Ideographs
                or 0xAC00 <= o <= 0xD7AF  # Hangul
                or 0xF900 <= o <= 0xFAFF  # CJK Compatibility Ideographs
                or 0xFF00 <= o <= 0xFFEF  # Fullwidth forms
                or 0x20000 <= o <= 0x2FA1F  # CJK Extension B-F & Compatibility Supplement
            )

        violations = []
        for path in targets:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if any(_is_cjk_or_fullwidth(ch) for ch in line):
                    violations.append(f"{path.name}:{lineno}")
        self.assertEqual(violations, [], "Production source must contain zero CJK/fullwidth characters: " + ", ".join(violations[:12]))

    def test_no_case_overfitting_in_prompts(self):
        brain_dir = Path(__file__).resolve().parent.parent / "brain" / "glide_brain"
        forbidden = ("chess.com", "feishu", "freeform", "pig head", "ring chart", "ppt cover")
        violations = []
        for name in ("semantic_gate.py", "realtime.py", "captions.py", "executor.py", "agent.py", "duplex_server.py"):
            low = (brain_dir / name).read_text(encoding="utf-8").lower()
            for term in forbidden:
                if term in low:
                    violations.append(f"{name} contains case-specific term {term!r}")
        self.assertEqual(violations, [], "Prompts must stay general (no case overfitting): " + "; ".join(violations))

    def test_instant_regex_module_removed(self):
        brain_dir = Path(__file__).resolve().parent.parent / "brain" / "glide_brain"
        self.assertFalse((brain_dir / "instant.py").exists())


class TestDynamicLexicon(unittest.TestCase):
    def test_no_hardcoded_builtin_words_and_multilingual_labels(self):
        self.assertFalse(hasattr(lexicon, "BUILTIN"))
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "lexicon.json"
            orig = lexicon.CACHE
            lexicon.CACHE = cache
            try:
                lx = lexicon.Lexicon()
                lx.set_apps(["Safari", "飞书", "Terminal"])
                lx.see({
                    "app": "Safari",
                    "elements": [
                        {"role": "Button", "name": "Compose"},
                        {"role": "StaticText", "name": "12:34"},
                        {"role": "StaticText", "name": "2026-12-30"},
                        {"role": "Link", "name": "项目周报"},
                    ],
                })
                words = lx.hotwords()
                self.assertIn("Safari", words)
                self.assertIn("Compose", words)
                self.assertIn("项目周报", words)
                self.assertNotIn("12:34", words)
                self.assertNotIn("2026-12-30", words)
            finally:
                lexicon.CACHE = orig


class TestSemanticGate(unittest.IsolatedAsyncioTestCase):
    async def test_turn_classification_echo_and_cache(self):
        calls = 0

        async def fake_complete(system: str, user: str, max_tokens: int):
            nonlocal calls
            calls += 1
            if "Nova, please stop now" in user:
                return {"intent": "STOP", "addressed": True, "complete": True, "summary": "stop"}
            if "Sam, stop" in user:
                return {"intent": "SIDE_TALK", "addressed": False, "complete": True, "summary": "other person"}
            if "don't stop" in user:
                return {"intent": "BACKCHANNEL", "addressed": True, "complete": True, "summary": "continue"}
            return {"intent": "COMMAND", "addressed": True, "complete": True, "summary": "cmd"}

        gate = semantic_gate.SemanticGate(fake_complete)
        # Self-echo is filtered acoustically/lexically without calling LLM
        v_echo = await gate.classify_turn("已完成保存", last_spoken="我已经帮你已完成保存了")
        self.assertEqual(v_echo.interruption_kind, "ignore")
        self.assertEqual(calls, 0)

        v_stop = await gate.classify_turn("Nova, please stop now.", active_task="You are Nova.")
        self.assertEqual(v_stop.interruption_kind, "stop")
        self.assertEqual(v_stop.legacy_kind, "stop")
        self.assertEqual(calls, 1)

        # Identical query hits LRU cache (zero extra LLM call)
        v_cached = await gate.classify_turn("Nova, please stop now.", active_task="You are Nova.")
        self.assertEqual(v_cached, v_stop)
        self.assertEqual(calls, 1)

        v_other = await gate.classify_turn("Sam, stop blocking the camera.", active_task="You are Nova.")
        self.assertEqual(v_other.interruption_kind, "ignore")

        v_neg = await gate.classify_turn("Nova, don't stop.", active_task="You are Nova.")
        self.assertEqual(v_neg.interruption_kind, "ignore")

    async def test_fast_route_enforces_structural_safety(self):
        async def scripted(system: str, user: str, max_tokens: int):
            if "quit" in user:
                return {"mode": "instant", "op": {"op": "key", "combo": "cmd+q"}, "label": "quit"}
            if "delete" in user:
                return {"mode": "instant", "op": {"op": "key", "combo": "cmd+delete"}, "label": "del"}
            if "open UnknownApp" in user:
                return {"mode": "instant", "op": {"op": "open", "app": "UnknownApp"}, "label": "open"}
            if "open Safari" in user:
                return {"mode": "instant", "op": {"op": "open", "app": "Safari"}, "label": "Open Safari"}
            if "scroll down" in user:
                return {"mode": "instant", "op": {"op": "scroll", "dy": -5}, "label": "Scroll down"}
            return {"mode": "plan", "prefetch_app": "Safari"}

        gate = semantic_gate.SemanticGate(scripted)
        # Destructive chords & uninstalled apps MUST be blocked structurally even if LLM suggests them
        self.assertEqual((await gate.route_fast("quit app", installed_apps=["Safari"])).mode, "plan")
        self.assertEqual((await gate.route_fast("delete file", installed_apps=["Safari"])).mode, "plan")
        self.assertEqual((await gate.route_fast("open UnknownApp", installed_apps=["Safari"])).mode, "plan")

        r_open = await gate.route_fast("open Safari", installed_apps=["Safari"])
        self.assertEqual((r_open.mode, r_open.op), ("instant", {"op": "open", "app": "Safari"}))

        r_scroll = await gate.route_fast("scroll down", installed_apps=["Safari"])
        self.assertEqual((r_scroll.mode, r_scroll.op), ("instant", {"op": "scroll", "dy": -5}))

        r_plan = await gate.route_fast("search papers on Safari", installed_apps=["Safari"])
        self.assertEqual((r_plan.mode, r_plan.prefetch_app), ("plan", "Safari"))

    async def test_eou_semantic_check(self):
        async def fake(system: str, user: str, max_tokens: int):
            return {"complete": "and cc" not in user and "give it" not in user}

        gate = semantic_gate.SemanticGate(fake)
        self.assertFalse(await gate.check_eou("Reply to Alice and cc"))
        self.assertFalse(await gate.check_eou("In feedback, give it."))
        self.assertTrue(await gate.check_eou("Reply to Alice and archive the message."))

    @unittest.skipUnless(HAS_CV, "requires numpy")
    async def test_controller_worker_speech_classify_ipc(self):
        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            writer = ring.SharedFrameWriter(fpath, 160, 120)
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8), time.time())

            async def fake_complete(system: str, user: str, max_tokens: int):
                if "Nova, stop" in user:
                    return {"intent": "STOP", "addressed": True, "complete": True}
                return {"intent": "SIDE_TALK", "addressed": False, "complete": True}

            class FakeHands:
                async def act(self, op):
                    return {"ok": True}

            class FakeFront:
                def __init__(self):
                    self.hands = FakeHands()
                    self.t_last_act = 0.0
                    self.last_said = ""
                    self.semantic_gate = semantic_gate.SemanticGate(fake_complete)

            code = (
                "def control(io):\n"
                "    io.frame(timeout=1.0)\n"
                "    v1 = io.classify_speech('Nova, stop now')\n"
                "    v2 = io.classify_speech('Sam, stop blocking')\n"
                "    io.log(f'verdicts={v1},{v2}')\n"
                "    io.done('done')\n"
            )
            ctrl = controller.VisionController(
                FakeFront(), code, "You are Nova", shared_frames_path=fpath, log=lambda m: None
            )
            await asyncio.wait_for(ctrl.run(), timeout=8.0)
            writer.close()
            self.assertTrue(any("verdicts=stop,ignore" in ln for ln in ctrl.logs), list(ctrl.logs))


class TestZeroRegexTextUtils(unittest.TestCase):
    def test_extract_numbers_and_strip_emoji(self):
        self.assertEqual(text_utils.extract_numbers("<point>245 510.5</point>"), [245.0, 510.5])
        self.assertEqual(text_utils.extract_numbers("click -12, 34.5"), [-12.0, 34.5])
        self.assertEqual(text_utils.strip_emoji("完成 ✅🎉").strip(), "完成")
        self.assertTrue(text_utils.is_echo("我已经帮你完成保存了", "我已经帮你完成保存了"))
        self.assertFalse(text_utils.is_echo("打开浏览器", "已完成保存"))
        # Short human STOP must NEVER be misclassified as self-echo of an assistant prompt.
        self.assertFalse(text_utils.is_echo("stop", "Should I stop now?"))
        self.assertFalse(text_utils.is_echo("停下", "需要我停下吗？"))


class TestHardenedConcurrencyAndSafety(unittest.IsolatedAsyncioTestCase):
    async def test_semantic_gate_strict_bool_cache_boundaries_and_fail_safe(self):
        calls = 0

        async def fake(system: str, user: str, max_tokens: int):
            nonlocal calls
            calls += 1
            if "TIMEOUT_NOW" in user:
                raise TimeoutError("gateway timeout")
            if "STRING_FALSE" in user:
                return {"intent": "SIDE_TALK", "addressed": "false", "complete": "false"}
            if "app26" in user:
                return {"mode": "instant", "op": {"op": "open", "app": "App26"}, "label": "open App26"}
            return {"intent": "COMMAND", "addressed": True, "complete": True}

        gate = semantic_gate.SemanticGate(fake)

        # String "false" must parse as False, not bool("false") == True.
        v_bool = await gate.classify_turn("STRING_FALSE", active_task="drafting")
        self.assertFalse(v_bool.addressed)
        self.assertFalse(v_bool.complete)

        # Timeout during active task fails safe (uncertain=True -> stop), never fail-open APPEND.
        v_to = await gate.classify_turn("TIMEOUT_NOW", active_task="drafting email")
        self.assertTrue(v_to.uncertain)
        self.assertEqual(v_to.interruption_kind, "stop")

        # Acoustic boundary: -14.9 dB vs -15.1 dB must NOT share cache bucket across -15.0 dB threshold.
        v_fg = await gate.classify_turn("keep going", active_task="drafting", acoustic_rel_db=-14.9)
        v_bg = await gate.classify_turn("keep going", active_task="drafting", acoustic_rel_db=-15.1)
        self.assertEqual(v_fg.intent, "COMMAND")
        self.assertEqual(v_bg.intent, "BACKGROUND")

        # Installed apps position 26 change must invalidate cached route!
        apps_with = [f"App{i}" for i in range(1, 27)]
        apps_without = [f"App{i}" for i in range(1, 26)] + ["Finder"]
        r1 = await gate.route_fast("open app26", installed_apps=apps_with)
        self.assertEqual(r1.mode, "instant")
        r2 = await gate.route_fast("open app26", installed_apps=apps_without)
        self.assertEqual(r2.mode, "plan")

        # Empty installed apps must not allow arbitrary app opens, and non-http URLs must be rejected.
        self.assertIsNone(gate._validate_atomic_op({"op": "open", "app": "Terminal"}, set()))
        self.assertIsNone(gate._validate_atomic_op({"op": "url", "url": "file:///etc/passwd"}, set()))
        self.assertIsNone(gate._validate_atomic_op({"op": "key", "combo": "cmd+w"}, set()))

    async def test_delayed_route_after_halt_dispatches_zero_actions(self):
        from glide_brain import config, realtime

        gate_release = asyncio.Event()
        acted: list[dict] = []

        class StubHands:
            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

            async def observe(self, **kw):
                return {"app": "Safari", "window": "Home", "elements": []}

        f = realtime.RealtimeFront(config.at_providers(dict(config.DEFAULTS)), StubHands(), lambda m: None)
        f.installed = ["Safari"]

        async def slow_route(*a, **kw):
            await gate_release.wait()
            return semantic_gate.FastRoute(mode="instant", op={"op": "open", "app": "Safari"}, label="Safari")

        f.semantic_gate.route_fast = slow_route
        f.submit("open Safari")
        await asyncio.sleep(0.02)
        f.halt()
        gate_release.set()
        await asyncio.sleep(0.05)
        self.assertEqual(acted, [])

    async def test_stop_during_wait_aborts_remaining_batch(self):
        from glide_brain import config, realtime

        acted: list[dict] = []

        class StubHands:
            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

            async def observe(self, **kw):
                return {"app": "Demo", "window": "Main", "elements": []}

            async def call(self, path, body=None):
                return {"ok": True}

        with tempfile.TemporaryDirectory() as d:
            feed = Path(d) / "events.jsonl"
            feed.write_text("", encoding="utf-8")
            f = realtime.RealtimeFront(
                config.at_providers(dict(config.DEFAULTS)),
                StubHands(),
                lambda m: None,
                audio_feed_path=str(feed),
            )

            async def fake_classify(text, **kw):
                return semantic_gate.TurnVerdict("STOP", True, True)

            f.semantic_gate.classify_turn = fake_classify

            async def inject_stop():
                await asyncio.sleep(0.08)
                with feed.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"kind": "speech", "t": time.monotonic(), "text": "stop now", "final": True}) + "\n")

            inj = asyncio.create_task(inject_stop())
            summary, seen_done = await f._drive(
                "wait then press space",
                0,
                first=[{"type": "wait", "ms": 600}, {"type": "key", "combo": "space"}, {"type": "done", "say": "ok"}],
            )
            await inj
            self.assertFalse(seen_done)
            self.assertEqual(summary, "Stopped")
            self.assertEqual(acted, [])

    async def test_duplex_backchannel_finishing_during_stop_never_reopens_gate(self):
        import numpy as np
        from glide_brain import duplex_server

        sent: list[dict] = []

        class FakeWS:
            async def send(self, raw):
                sent.append(json.loads(raw))

        class FakePlanner:
            async def complete(self, messages, **kw):
                return {
                    "content": "Clicking save",
                    "calls": [{"id": "c1", "name": "browser_click", "arguments": '{"ref":"save"}'}],
                    "usage": {},
                }

        class FakeGate:
            async def complete(self, messages, **kw):
                txt = messages[-1]["content"]
                if "stop right now" in txt.lower():
                    return {"content": json.dumps({"intent": "STOP", "addressed": True, "complete": True})}
                return {"content": json.dumps({"intent": "BACKCHANNEL", "addressed": True, "complete": True})}

        class FakeASR:
            async def transcribe(self, audio, **kw):
                return "keep going"

        class FakeTTS:
            async def synthesize(self, text, lang="en"):
                return b"\x00\x00" * 160

        sess = duplex_server.GlideDuplexSession(
            FakeWS(),
            model_name="test",
            planner_llm=FakePlanner(),
            gate_llm=FakeGate(),
            asr=FakeASR(),
            tts=FakeTTS(),
            vad_factory=lambda: (lambda frame: 0.0),
        )
        sess.chat_tools = [{"type": "function", "function": {"name": "browser_click", "parameters": {"type": "object"}}}]
        sess._vad_turn_index = 1
        sess._first_task_action_sent = True
        sess.ledger.add_opening("Draft email")

        # Simulate: Segment A (backchannel) finished, Segment B (STOP) is actively speaking!
        sess._active_speech_segments.update({"usr_A", "usr_B"})
        sess._vad_speaking = True
        sess._sync_speech_gate()
        self.assertFalse(sess._speech_gate_clear.is_set())

        # Segment A finishes as BACKCHANNEL -> gate MUST remain closed because usr_B is still speaking!
        await sess._process_user_segment(
            item_id="usr_A",
            audio_16k=np.zeros(1600, dtype=np.float32),
            rel_db=0.0,
            turn_index=1,
            emitted_start=True,
            start_ms=0,
            end_ms=100,
            cached_text="keep going",
        )
        self.assertFalse(sess._speech_gate_clear.is_set())
        self.assertFalse(sess._gate_is_open())
        tool_events = [e for e in sent if e.get("type") == "response.output_item.done" and (e.get("item") or {}).get("type") == "function_call"]
        self.assertEqual(tool_events, [])

    @unittest.skipUnless(HAS_CV, "requires numpy")
    async def test_controller_audio_prewarm_actually_warms_cache(self):
        calls = 0

        async def counting_complete(system: str, user: str, max_tokens: int):
            nonlocal calls
            calls += 1
            return {"intent": "STOP", "addressed": True, "complete": True}

        class FakeHands:
            async def act(self, op):
                return {"ok": True}

        class FakeFront:
            def __init__(self):
                self.hands = FakeHands()
                self.t_last_act = 0.0
                self.last_said = ""
                self.semantic_gate = semantic_gate.SemanticGate(counting_complete)

        with tempfile.TemporaryDirectory() as d:
            fpath = str(Path(d) / "frames.bin")
            feed = Path(d) / "events.jsonl"
            feed.write_text("", encoding="utf-8")
            writer = ring.SharedFrameWriter(fpath, 160, 120)
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8), time.time())

            code = (
                "def control(io):\n"
                "    io.frame(timeout=1.0)\n"
                "    io.sleep(0.35)\n"
                "    v = io.classify_speech('Nova, stop right now')\n"
                "    io.log(f'prewarmed={v}')\n"
                "    io.done('done')\n"
            )
            front = FakeFront()
            ctrl = controller.VisionController(
                front,
                code,
                "You are Nova",
                shared_frames_path=fpath,
                audio_feed_path=str(feed),
                agent_names=("Nova",),
                log=lambda m: None,
            )

            async def write_speech():
                await asyncio.sleep(0.12)
                with feed.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"kind": "speech", "t": time.monotonic(), "text": "Nova, stop right now", "final": True}) + "\n")

            t_w = asyncio.create_task(write_speech())
            await asyncio.wait_for(ctrl.run(), timeout=8.0)
            await t_w
            writer.close()
            self.assertTrue(any("prewarmed=stop" in ln for ln in ctrl.logs), list(ctrl.logs))
            # Prewarm warmed the exact normalized cache key -> only 1 LLM call total!
            self.assertEqual(calls, 1)

    async def test_llm_act_honors_explicit_high_effort_on_chat_completions(self):
        import httpx
        from glide_brain.llm import LLM

        captured: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            captured.append(json.loads(req.content))
            sse = 'data: {"choices":[{"delta":{"content":"{\\"actions\\":[{\\"type\\":\\"done\\",\\"say\\":\\"ok\\"}]}"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

        llm = LLM(
            {
                "model": "deepseek-v4.1-flash-1214",
                "api": "chat",
                "base_url": "https://example.local/v1",
                "key": "TEST",
                "extra": {"reasoning_effort": "low"},
                "think_extra": {"reasoning_effort": "medium"},
            }
        )
        llm.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await llm.act("sys", "usr", None, effort="high")
            self.assertEqual(captured[-1].get("reasoning_effort"), "high")
        finally:
            await llm.aclose()

    def test_repeat_requires_explicit_reversible_and_checks_interval_and_times(self):
        from glide_brain import reflex

        class DummyFront:
            def __init__(self):
                self.hands = None
                self.obs = {"elements": [{"id": 1, "role": "Button", "name": "Send", "x": 100, "y": 100}]}

        rep = reflex.Repeat(DummyFront(), {}, lambda m: None)
        with self.assertRaises(ValueError):
            rep.rules({"type": "repeat", "do": {"type": "click", "id": 1}, "every_ms": 500})
        rep.rules({"type": "repeat", "do": {"type": "click", "id": 1, "irreversible": False}, "every_ms": 500, "times": 3})
        self.assertTrue(rep.same({"type": "repeat", "do": {"type": "click", "id": 1, "irreversible": False}, "every_ms": 500, "times": 3}))
        self.assertFalse(rep.same({"type": "repeat", "do": {"type": "click", "id": 1, "irreversible": False}, "every_ms": 1200, "times": 3}))
        self.assertFalse(rep.same({"type": "repeat", "do": {"type": "click", "id": 1, "irreversible": False}, "every_ms": 500, "times": 5}))

    async def test_speculative_parallel_observe_eliminates_duplicate_capture_and_outbox_leak(self):
        from glide_brain import captions, config

        obs_calls = 0
        route_started = asyncio.Event()

        class CountingHands:
            async def observe(self, **kw):
                nonlocal obs_calls
                obs_calls += 1
                await asyncio.sleep(0.05)
                return {
                    "app": "Demo",
                    "window": "Main",
                    "pid": 42,
                    "elements": [{"id": 1, "role": "Button", "name": "OK", "x": 100, "y": 100}],
                    "screenshot": {"image": "ZmFrZQ==", "width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0},
                }

            async def call(self, path, body=None):
                return {"pid": 42, "apps": ["Demo"], "own_pid": 1}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, CountingHands(), lambda m: None)

        async def slow_route(*a, **kw):
            route_started.set()
            await asyncio.sleep(0.08)
            return semantic_gate.FastRoute(mode="plan")

        async def fake_act(*a, **kw):
            return {"actions": [{"type": "done", "outcome": "already_done", "say": "done"}]}

        f.semantic_gate.route_fast = slow_route
        f.precise.act = fake_act
        f.submit("check the main page")
        await asyncio.sleep(0.25)
        # Only ONE screenshot capture happened (in parallel with route_fast) and was reused in look 0!
        self.assertEqual(obs_calls, 1)
        # Single-hop CaptionFront (ws=None) never leaks base64 screenshots into outbox!
        self.assertEqual(f.outbox.qsize(), 0)

    async def test_voice_stop_does_not_wait_for_slow_observation(self):
        from glide_brain import config, realtime

        slow_obs_gate = asyncio.Event()
        statuses: list[str] = []

        class SlowObsHands:
            async def observe(self, **kw):
                await slow_obs_gate.wait()
                return {"app": "Demo", "window": "Main", "elements": []}

            async def status(self, state, *a, **kw):
                statuses.append(state)
                return {"ok": True}

            async def act(self, op):
                return {"ok": True}

        f = realtime.RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), SlowObsHands(), lambda m: None, caption=lambda: "停下")
        f.t_speech_start = 1.0
        f.caption_at = 2.0
        f.task_open = True

        async def fast_stop(*a, **kw):
            return semantic_gate.TurnVerdict("STOP", True, True)

        f.semantic_gate.classify_turn = fast_stop
        obs_task = asyncio.create_task(f._observe())
        t0 = time.perf_counter()
        await asyncio.wait_for(f._respond(obs_task), timeout=0.5)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        obs_task.cancel()
        self.assertIn("stopped", statuses)
        self.assertFalse(f.task_open)
        self.assertLess(elapsed_ms, 200.0)

    async def test_caption_insert_failed_answer_halts_instead_of_silent_save(self):
        from glide_brain import captions, config

        acted: list[dict] = []
        statuses: list[tuple[str, str]] = []

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Mail", "window": "Compose", "pid": 10, "elements": [], "screenshot": {"image": "ZmFrZQ==", "width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}}

            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def status(self, state, text=None, steps=None):
                statuses.append((state, str(text or "")))
                return {"ok": True}

            async def note(self, text):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.task_open = True
        f.request = "Draft email and click Save"

        async def pending_save():
            await f._audio_gate.wait()
            await f._perform({"op": "click", "x": 100, "y": 100})

        f.exec_task = asyncio.create_task(pending_save())
        f._speech_frozen = True
        f._audio_gate.clear()

        async def classify_insert(*a, **kw):
            return semantic_gate.TurnVerdict("INSERT", True, True, "who sent email 2")

        async def failing_answer(*a, **kw):
            return ""

        f._classify_utterance = classify_insert
        f._answer_detour_now = failing_answer
        await f._handle_midtask_speech("Quick detour: who sent email 2?", "", time.perf_counter())
        await asyncio.sleep(0.05)
        self.assertEqual(acted, [])
        self.assertTrue(any(st == "stopped" for st, _ in statuses), statuses)

    async def test_voice_prefetch_updates_work_pid_and_audio_stop_reports_stopped(self):
        from glide_brain import captions, config

        statuses: list[tuple[str, str]] = []

        class SwitchHands:
            def __init__(self):
                self.front_app = "Finder"
                self.front_pid = 241

            async def observe(self, **kw):
                return {
                    "app": self.front_app,
                    "window": "Main",
                    "pid": self.front_pid,
                    "elements": [],
                    "screenshot": {"image": "ZmFrZQ==", "width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0},
                }

            async def act(self, op):
                if op.get("op") == "open" and op.get("app") == "Safari":
                    self.front_app = "Safari"
                    self.front_pid = 242
                    return {"ok": True, "pid": 242}
                return {"ok": True}

            async def status(self, state, text=None, steps=None):
                statuses.append((state, str(text or "")))
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, SwitchHands(), lambda m: None, caption=lambda: "打开 Safari 搜论文")
        f.installed = ["Safari", "Finder"]
        f.obs = {"app": "Finder", "window": "Desktop", "pid": 241, "elements": []}
        f.work_pid = 241
        f.t_speech_start = 1.0
        f.caption_at = 2.0

        async def fake_unified(*a, **kw):
            return semantic_gate.TurnRoute(
                semantic_gate.TurnVerdict("COMMAND", True, True, "search in Safari"),
                semantic_gate.FastRoute("plan", prefetch_app="Safari"),
            )

        asked = []
        f._classify_and_route_utterance = fake_unified
        f._head_start = lambda: None
        f._ask_when_free = lambda: asyncio.sleep(0)
        await f._respond(None)
        self.assertEqual(f.work_pid, 242)

        # Verify audio-feed STOP emits status("stopped"), NOT status("done").
        statuses.clear()
        f._audio_stopped = True
        async def stopped_drive(goal, turn0, first=None):
            return "已停止", False
        f._drive = stopped_drive
        await f._take_over("demo")
        self.assertEqual(statuses[-1][0], "stopped")

    async def test_llm_reasoning_content_sets_started_json_mode_and_dsml_recovery(self):
        import httpx
        from glide_brain.llm import LLM, parse_json

        # 1. DSML markup recovery without regex: authentic DSML parses, negated prose does NOT!
        dsml = '<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name="click">\n<\uff5cDSML\uff5c parameter name="id">12</\uff5cDSML\uff5c parameter>\n</\uff5cDSML\uff5c invoke>\n</\uff5cDSML\uff5c calls>'
        parsed = parse_json(dsml)
        self.assertEqual(parsed, {"actions": [{"type": "click", "id": 12}]})
        self.assertIsNone(parse_json('Do NOT invoke name="key" parameter name="combo">cmd+w<'))
        # Truncated/unterminated parameter inside DSML must be rejected wholly (never silently drop irreversible=true!)
        trunc_dsml = '<\uff5cDSML\uff5c invoke name="key"><\uff5cDSML\uff5c parameter name="combo">cmd+w</\uff5cDSML\uff5c parameter><\uff5cDSML\uff5c parameter name="irreversible">true</\uff5cDSML\uff5c invoke>'
        self.assertIsNone(parse_json(trunc_dsml))

        # 2. Streaming reasoning_content marks progress (preventing premature hedged retry) and sends json_object
        calls = 0
        captured: list[dict] = []

        async def handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            captured.append(json.loads(req.content))

            class _SlowReasonStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield b'data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}\n\n'
                    await asyncio.sleep(0.18)
                    yield b'data: {"choices":[{"delta":{"content":"{\\"actions\\":[{\\"type\\":\\"done\\",\\"say\\":\\"ok\\"}]}"}}]}\n\n'
                    yield b"data: [DONE]\n\n"

            return httpx.Response(200, stream=_SlowReasonStream(), headers={"content-type": "text/event-stream"})

        llm = LLM(
            {
                "model": "deepseek-v4.1-flash-1214",
                "api": "chat",
                "base_url": "https://example.local/v1",
                "key": "TEST",
                "extra": {"reasoning_effort": "low"},
            }
        )
        llm.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            res = await llm.act("sys", "usr", None, late_s=0.06)
            self.assertEqual(res["actions"][0]["type"], "done")
            # Must NOT have fired a duplicate hedged request while reasoning_content was streaming!
            self.assertEqual(calls, 1)
            self.assertEqual(captured[0].get("response_format"), {"type": "json_object"})
        finally:
            await llm.aclose()

    async def test_midtask_queue_preserves_user_correction_under_trailing_noise_and_tracks_rel_db(self):
        import array
        from glide_brain import captions, config

        submitted: list[str] = []

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Freeform", "window": "Untitled", "pid": 9, "elements": []}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.obs = {"app": "Freeform", "window": "Untitled", "pid": 9}
        f.task_open = True
        f.request = "画一个猪头。"
        f.exec_task = asyncio.create_task(asyncio.sleep(5))

        # Calibrate foreground RMS (~0.20) and feed distant noise (~0.04 -> ~ -14 dB)
        f._update_fg_baseline(0.20)
        quiet_pcm = array.array("h", [int(0.04 * 32767)] * 640).tobytes()
        f._begin()
        f.feed(quiet_pcm)
        rel_db, _ = f._measure_utterance_rel_db()
        self.assertIsNotNone(rel_db)
        self.assertLess(rel_db, -10.0)
        f._end()

        seen_order: list[str] = []

        async def fake_classify(said, **kw):
            seen_order.append(said)
            if "备忘录" in said:
                await asyncio.sleep(0.06)
                return semantic_gate.TurnVerdict("CORRECTION", True, True, "draw in Notes")
            return semantic_gate.TurnVerdict("SIDE_TALK", False, True, "noise")

        async def fake_submit(text, t, show="", **kw):
            submitted.append(text)

        f._classify_utterance = fake_classify
        f._submit_text = fake_submit
        f._speech_frozen = True
        f.heard("我让你在备忘录中画。")
        await asyncio.sleep(0.01)
        # Trailing noise arrives while the user's real correction is still classifying!
        f.heard("你好，嗯，再见。")
        await asyncio.sleep(0.15)
        f.exec_task.cancel()
        self.assertEqual(seen_order, ["我让你在备忘录中画。", "你好，嗯，再见。"])
        self.assertTrue(any("备忘录" in s for s in submitted), submitted)

    async def test_drag_releases_by_default_paste_svg_and_sustained_manual_takeover_halts(self):
        from glide_brain import captions, config

        ops: list[dict] = []
        statuses: list[tuple[str, str]] = []

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Notes", "window": "Notes", "pid": 7, "elements": []}

            async def act(self, op):
                ops.append(op)
                return {"ok": True}

            async def call(self, path, body=None):
                return {"grid": "AA" * 64}

            async def status(self, state, text=None, steps=None):
                statuses.append((state, str(text or "")))
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.shot = {"width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}
        f.obs = {"app": "Notes", "window": "Notes", "pid": 7, "elements": [], "frame": [0, 0, 1000, 1000]}
        f.work_pid = 7

        # 1. drag releases cleanly by default (hold=False)
        await f._drive_act({"type": "drag", "path": [[200, 200], [200, 350]]})
        drag_ops = [o for o in ops if o.get("op") == "drag"]
        self.assertTrue(drag_ops)
        self.assertFalse(drag_ops[-1].get("hold"))

        # 2. draw supports >3 strokes (up to 24)
        paths, why = f._strokes({"strokes": [{"points": [[100 + i * 10, 200], [100 + i * 10, 260]]} for i in range(8)]})
        self.assertEqual(why, "")
        self.assertEqual(len(paths), 8)

        # 3. paste_svg dispatches paste_image with expect_pid
        lbl, note, bad = await f._drive_act({"type": "paste_svg", "svg": "<svg width='256' height='256'><circle cx='128' cy='128' r='80'/></svg>"})
        p_ops = [o for o in ops if o.get("op") == "paste_image"]
        self.assertTrue(p_ops)
        self.assertEqual(p_ops[-1].get("expect_pid"), 7)
        self.assertEqual(lbl, "Paste graphic")

        # 4. Sustained manual takeover halts cleanly instead of fighting user
        f.task_open = True
        f.t_first_action = time.perf_counter() - 5.0
        f.t_task = time.perf_counter() - 6.0
        f.user_input("click")
        f.user_input("key")
        await asyncio.sleep(0.05)
        self.assertFalse(f.task_open)
        self.assertTrue(any(st == "stopped" and "Manual takeover" in txt for st, txt in statuses), statuses)

    async def test_p0_halt_blocks_delayed_switch_and_speech_gates_irreversible_confirm(self):
        from glide_brain import captions, config

        acted: list[dict] = []
        statuses: list[tuple[str, str]] = []

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Mail", "window": "Compose", "pid": 10, "elements": [], "screenshot": {"image": "ZmFrZQ==", "width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}}

            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def call(self, path, body=None):
                return {"grid": ""}

            async def status(self, state, text=None, steps=None):
                statuses.append((state, str(text or "")))
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.18)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.obs = {"app": "Mail", "window": "Compose", "pid": 10, "elements": []}
        f.installed = ["Safari", "Mail"]

        # P0-1: Delayed SWITCH classification after explicit halt() dispatches ZERO actions
        f.task_open = True
        f.request = "Draft email"
        f.exec_task = asyncio.create_task(asyncio.sleep(5))

        async def slow_switch(*a, **kw):
            await asyncio.sleep(0.08)
            return semantic_gate.TurnVerdict("SWITCH", True, True, "open Safari")

        async def instant_safari(*a, **kw):
            return semantic_gate.FastRoute("instant", {"op": "open", "app": "Safari"}, "Open Safari")

        f._classify_utterance = slow_switch
        f.semantic_gate.route_fast = instant_safari
        f.heard("open Safari")
        await asyncio.sleep(0.02)
        f.halt()
        await asyncio.sleep(0.15)
        self.assertEqual(acted, [])

        # P0-2: Speech starting during irreversible confirm_s window halts action BEFORE hands.act()!
        f._audio_stopped = False
        f._audio_gate.set()
        perf = asyncio.create_task(f._perform({"op": "key", "combo": "return"}, irreversible=True))
        await asyncio.sleep(0.04)
        f._audio_gate.clear()
        f.halt()
        ok, note, _ = await perf
        # Verify reconnect method `_resume_task` is never shadowed by an instance attribute
        self.assertTrue(callable(f._resume_task))

        # Verify delayed PTT SWITCH with `cut` active dispatches ZERO actions after halt()
        f._audio_stopped = False
        f.set_aside = {"request": "Draft email", "steps": [], "notes": [], "did_risky": False, "resumes": 0, "gain": [1.0, 1.0], "before": "", "by_voice": False, "work_pid": 0, "t_first_action": 0.0, "t_stop": 0.0, "t_task": 0.0, "looks": 0, "memo": "", "think": False, "going": None}
        f.semantic_gate.classify_turn = slow_switch
        ptt = asyncio.create_task(f.key_up("close window"))
        await asyncio.sleep(0.02)
        f.halt()
        await ptt
        self.assertEqual(acted, [])

        # Verify earlier BACKCHANNEL finishing while a newer utterance is actively talking keeps _audio_gate locked!
        f._audio_stopped = False
        f.task_open = True
        f.request = "Send email"
        f.exec_task = asyncio.create_task(asyncio.sleep(5))
        f.talking = True
        f._speech_frozen = True
        f._audio_gate.clear()
        f._midtask_q.put_nowait(("uh huh", "", time.perf_counter(), None, 0.0))

        async def backchannel_cls(*a, **kw):
            return semantic_gate.TurnVerdict("BACKCHANNEL", True, True, "uh huh")

        f._classify_utterance = backchannel_cls
        await f._drain_midtask_queue()
        self.assertFalse(f._audio_gate.is_set())
        f.halt()

    async def test_p1_fifo_stop_preempts_correction_draw_aborts_and_paste_requires_grid(self):
        import httpx
        from glide_brain import captions, config
        from glide_brain.llm import LLM

        acted: list[dict] = []

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 5, "elements": []}

            async def act(self, op):
                acted.append(op)
                if len(acted) == 1 and op.get("op") == "drag":
                    return {"ok": False, "error": "aborted"}
                return {"ok": True}

            async def call(self, path, body=None):
                return {}  # grid unavailable

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.shot = {"width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}
        f.obs = {"app": "Editor", "window": "Doc", "pid": 5, "elements": [], "frame": [0, 0, 1000, 1000]}

        # P1-3: Queued CORRECTION followed immediately by STOP executes ZERO redirect actions
        submitted: list[str] = []

        async def slow_cls(said, **kw):
            if "blue" in said:
                await asyncio.sleep(0.06)
                return semantic_gate.TurnVerdict("CORRECTION", True, True, "blue")
            return semantic_gate.TurnVerdict("STOP", True, True, "stop")

        async def track_sub(text, *a, **kw):
            submitted.append(text)

        f._classify_utterance = slow_cls
        f._submit_text = track_sub
        f.task_open = True
        f.request = "Draw red circle"
        f.exec_task = asyncio.create_task(asyncio.sleep(5))
        f.heard("make it blue")
        await asyncio.sleep(0.01)
        f.heard("stop")
        await asyncio.sleep(0.15)
        self.assertEqual(submitted, [])
        self.assertFalse(f.task_open)

        # P1-4a: draw stops on first failed stroke instead of executing all strokes
        f._audio_stopped = False
        f._audio_gate.set()
        lbl, note, bad = await f._drive_act(
            {"type": "draw", "strokes": [{"points": [[100, 200], [150, 200]]}, {"points": [[200, 200], [250, 200]]}]}
        )
        self.assertTrue(bad)
        self.assertEqual(len(acted), 1)
        self.assertIn("failed", note)

        # P1-4b: paste_image reports unverified failure when grid capture fails
        note_p, bad_p = await f._effect({"op": "paste_image"}, {"ok": True}, None, None)
        self.assertTrue(bad_p)
        self.assertIn("unverified", note_p)

        # P1-2: HTTP 400 on auto-injected response_format retries cleanly without response_format
        seen_bodies: list[dict] = []

        async def rf_handler(req: httpx.Request) -> httpx.Response:
            b = json.loads(req.content)
            seen_bodies.append(b)
            if "response_format" in b:
                return httpx.Response(400, content=b'{"error":"response_format unsupported"}')
            sse = b'data: {"choices":[{"delta":{"content":"{\\"actions\\":[{\\"type\\":\\"done\\",\\"say\\":\\"ok\\"}]}"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

        llm = LLM({"model": "test-model", "api": "chat", "base_url": "https://example.local/v1", "key": "TEST"})
        llm.http = httpx.AsyncClient(transport=httpx.MockTransport(rf_handler))
        try:
            res = await llm.act("sys", "usr", None)
            self.assertEqual(res["actions"][0]["type"], "done")
            self.assertEqual(len(seen_bodies), 2)
            self.assertIn("response_format", seen_bodies[0])
            self.assertNotIn("response_format", seen_bodies[1])
        finally:
            await llm.aclose()


class TestGeneralizationAndContinuity(unittest.IsolatedAsyncioTestCase):
    def test_zero_case_specific_overfitting_in_production_source(self):
        """Production source must contain zero benchmark/app-specific overfitting recipes."""
        root = Path(__file__).resolve().parents[1]
        forbidden = (
            "penguin", "foley", "flowerpot", "puddle", "7-cup", "pearl",
            "piano", "conveyor", "gripper", "igloo", "slideshow",
            "feishu", "douban", "chess.com", "freeform", "pig head",
        )
        files = sorted((root / "brain" / "glide_brain").glob("*.py")) + sorted((root / "app" / "Sources" / "Glide").glob("*.swift"))
        violations: list[str] = []
        for p in files:
            low = p.read_text(encoding="utf-8").lower()
            for tok in forbidden:
                if tok in low:
                    violations.append(f"{p.relative_to(root)}:{tok}")
        self.assertEqual(violations, [], f"Case-specific overfitting found: {violations}")

    async def test_utterance_stitcher_merges_incomplete_pause_and_flushes_on_timeout(self):
        from glide_brain import captions, config

        executed: list[str] = []

        class QuietHands:
            async def observe(self, **kw):
                return {"app": "Browser", "window": "Home", "pid": 11, "elements": []}

            async def call(self, path, body=None):
                return {"pid": 11, "apps": ["Browser"], "own_pid": 1}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        cur_cap = ""
        f = captions.front(cfg, QuietHands(), lambda m: None, caption=lambda: cur_cap)

        async def fake_route_cls(said, **kw):
            if said.strip() == "find an":
                return semantic_gate.TurnRoute(
                    semantic_gate.TurnVerdict("COMMAND", True, False, said),
                    semantic_gate.FastRoute("plan"),
                )
            return semantic_gate.TurnRoute(
                semantic_gate.TurnVerdict("COMMAND", True, True, said),
                semantic_gate.FastRoute("plan"),
            )

        async def fake_take_over(goal, first=None):
            executed.append(goal)

        f._classify_and_route_utterance = fake_route_cls
        f._take_over = fake_take_over

        # Part 1 arrives incomplete -> held briefly instead of firing prematurely or dropping
        cur_cap = "find an"
        f.heard("find an")
        await asyncio.sleep(0.06)
        self.assertEqual(executed, [])
        self.assertEqual(f._pending_clause, "find an")

        # Part 2 arrives within grace window -> stitched cleanly into one full command
        cur_cap = "action movie"
        f.heard("action movie")
        await asyncio.sleep(0.08)
        self.assertEqual(executed, ["find an action movie"])

    async def test_switch_uses_instant_route_and_prompt_includes_last_spoken(self):
        seen_prompts: list[str] = []

        async def fake_complete(sys_p: str, user_p: str, max_t: int) -> dict:
            seen_prompts.append(user_p)
            return {
                "intent": "SWITCH",
                "addressed": True,
                "complete": True,
                "summary": "open browser",
                "replaces_old": "",
                "mode": "instant",
                "op": {"op": "open", "app": "Google Chrome"},
                "label": "Open Google Chrome",
                "prefetch_app": "",
                "answer": "",
            }

        gate = semantic_gate.SemanticGate(fake_complete)
        tr = await gate.classify_and_route(
            "open chrome",
            last_spoken="I opened the whiteboard app.",
            installed_apps=["Google Chrome", "Notes"],
            front_app="Notes",
        )
        self.assertEqual(tr.verdict.intent, "SWITCH")
        self.assertEqual(tr.route.mode, "instant")
        self.assertEqual(tr.route.op, {"op": "open", "app": "Google Chrome"})
        self.assertIn("Last assistant reply: I opened the whiteboard app.", seen_prompts[-1])

    async def test_casual_mouse_move_never_halts_while_deliberate_clicks_do(self):
        from glide_brain import captions, config

        class StubHands:
            async def observe(self, **kw):
                return {"app": "Notes", "window": "Main", "pid": 9, "elements": []}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, StubHands(), lambda m: None)
        f.task_open = True
        f.t_task = time.perf_counter() - 5.0
        f.t_first_action = time.perf_counter() - 3.0
        f.request = "Write report"

        # Repeated casual trackpad pointer moves yield briefly but NEVER kill the task
        for _ in range(5):
            f.user_input("move")
        self.assertTrue(f.task_open)
        self.assertFalse(f._audio_stopped)

        # Two deliberate clicks cleanly hand control to the user and halt
        f.user_input("click")
        f.user_input("click")
        self.assertFalse(f.task_open)
        self.assertTrue(f._audio_stopped)
        f.halt()

    async def test_asr_listener_keeps_session_across_finals_and_replays_drop_buffer(self):
        from glide_brain import asr

        created: list[object] = []

        class FakeStream:
            def __init__(self, cfg, corpus, on_partial, on_final):
                self.on_partial = on_partial
                self.on_final = on_final
                self.fed: list[bytes] = []
                self.ended = False
                self.error = None
                self.ended_ms = 0
                self._done = asyncio.Event()
                created.append(self)

            def start(self):
                return self

            def feed(self, pcm: bytes):
                self.fed.append(pcm)

            def end(self):
                self.ended = True
                self._done.set()

            async def wait(self, timeout=8):
                await self._done.wait()

        orig = asr.Stream
        asr.Stream = FakeStream
        try:
            finals: list[str] = []
            lst = asr.Listener(
                {"asr": {}},
                lambda: {"context": "{}"},
                lambda: None,
                lambda t: None,
                finals.append,
                log=lambda m: None,
            )
            lst.start()
            self.assertEqual(len(created), 1)
            # Final utterance must NOT tear down or recreate the persistent WebSocket
            created[0].on_final("first sentence")
            self.assertEqual(finals, ["first sentence"])
            self.assertEqual(len(created), 1)
            self.assertFalse(created[0].ended)

            # Audio arriving during a reconnect window is buffered and replayed to the new stream
            lst._reconnecting = True
            lst.feed(b"\x01\x02" * 400)
            lst._new()
            self.assertEqual(len(created), 2)
            self.assertEqual(b"".join(created[1].fed), b"\x01\x02" * 400)
            lst.stop()
        finally:
            asr.Stream = orig

    async def test_executor_uses_observed_pid_and_resets_stale_work_pid_on_refused(self):
        from glide_brain import captions, config

        seen_ops: list[dict] = []

        class PidHands:
            async def observe(self, **kw):
                return {"app": "Notes", "window": "Doc", "pid": 77, "elements": []}

            async def call(self, path, body=None):
                return {"grid": ""}

            async def act(self, op):
                seen_ops.append(dict(op))
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, PidHands(), lambda m: None)
        f.work_pid = 999  # stale PID from an earlier app
        f.obs = {"app": "Notes", "window": "Doc", "pid": 77, "elements": []}
        ok, _, _ = await f._perform({"op": "key", "combo": "cmd+n", "times": 1})
        self.assertTrue(ok)
        self.assertEqual(seen_ops[-1].get("expect_pid"), 77)

    async def test_codex_r3_regressions_merged_corrections_halt_epoch_batch_pid_type_verify_and_echo(self):
        from glide_brain import asr, captions, config

        seen_ops: list[dict] = []

        class BatchHands:
            async def observe(self, **kw):
                return {"app": "Chrome", "window": "Tab", "pid": 111, "elements": []}

            async def call(self, path, body=None):
                return {"grid": ""}

            async def act(self, op):
                seen_ops.append(dict(op))
                if op.get("op") == "open":
                    return {"ok": True, "pid": 222}
                if op.get("op") == "click" and op.get("x") == 999.0:
                    return {"ok": False, "error": "focus failed"}
                return {"ok": True}

            async def status(self, *a, **kw):
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, BatchHands(), lambda m: None)
        f.obs = {"app": "Chrome", "window": "Tab", "pid": 111, "elements": []}
        f.shot = {"width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}

        # 1. [open(Notes -> pid 222), key(cmd+n)] in one batch MUST send expect_pid=222, NOT stale 111!
        await f._perform({"op": "open", "app": "Notes"})
        await f._perform({"op": "key", "combo": "cmd+n", "times": 1})
        self.assertEqual(seen_ops[-1].get("expect_pid"), 222)

        # 2. Strict type verification: '12' must NOT match '1200' and 'AB' must NOT match 'A B'
        _, bad_12 = await f._effect({"op": "type", "text": "12", "replace": True}, {"ok": True, "value": "1200"}, None, None)
        _, bad_ab = await f._effect({"op": "type", "text": "AB", "replace": True}, {"ok": True, "value": "A B"}, None, None)
        _, ok_exact = await f._effect({"op": "type", "text": "12", "replace": True}, {"ok": True, "value": "12"}, None, None)
        self.assertTrue(bad_12)
        self.assertTrue(bad_ab)
        self.assertFalse(ok_exact)

        # 3. Failed coordinate focus click MUST abort type instead of overwriting focused field!
        before_n = len(seen_ops)
        _, note_c, bad_c = await f._drive_act({"type": "type", "x": 999, "y": 10, "text": "danger", "replace": "false"})
        self.assertTrue(bad_c)
        self.assertIn("focus failed", note_c)
        self.assertEqual(len(seen_ops), before_n + 1)  # only the failed click ran, ZERO type ops!

        # 4. Echo suppression MUST NOT swallow user reply when asked=True or after 4s expiry!
        f.last_said = "Should I cancel the order?"
        f.last_said_at = time.perf_counter()
        f.asked = True
        self.assertFalse(f._is_recent_self_echo("Cancel the order"))
        f.asked = False
        f.last_said_at = time.perf_counter() - 5.0
        self.assertFalse(f._is_recent_self_echo("Cancel the order"))

        # 5. reset() clears asked and last_said cleanly
        f.asked = True
        f.last_said = "Should I cancel?"
        await f.reset()
        self.assertFalse(f.asked)
        self.assertEqual(f.last_said, "")

        # 6. Sequential mid-task corrections MERGE both price and quantity instead of last-wins overwrite!
        submitted: list[str] = []

        async def cls_both(said, **kw):
            return semantic_gate.TurnVerdict("CORRECTION", True, True, said)

        async def cap_sub(text, *a, **kw):
            submitted.append(text)

        f._classify_utterance = cls_both
        f._submit_text = cap_sub
        f.task_open = True
        f.request = "Buy 500 NVDA limit 54.00 draft only"
        f.exec_task = asyncio.create_task(asyncio.sleep(5))
        f.partial("change price")
        f.heard("change price to 53.10")
        f.partial("quantity")
        f.heard("quantity to 40")
        await asyncio.sleep(0.12)
        self.assertEqual(len(submitted), 1)
        self.assertIn("53.10", submitted[0])
        self.assertIn("40", submitted[0])
        self.assertIn("draft only", submitted[0])

        # 7. Late pre-halt final transcript MUST NOT revive a halted task!
        f.halt()
        f.partial("open browser")
        f.halt()
        revived = []
        f._speech_taken = lambda: revived.append("revived")
        f.heard("open browser")
        self.assertEqual(revived, [])

        # 8. Utterance.finish() preserves trailing partial qualifier after a final!
        u = asr.Utterance({"asr": {}}, None, lambda t: None)
        u.finals = ["buy 100"]
        u.stream.partial = "do not send"
        u.stream.feed = lambda b: None
        u.stream.end = lambda: None
        async def noop_wait(timeout=8):
            return None
        u.stream.wait = noop_wait
        full_ptt = await u.finish()
        self.assertEqual(full_ptt, "buy 100 do not send")

    async def test_codex_r4_all_p0_gates_echo_expiry_stale_obs_ws_bool_and_fail_status(self):
        from glide_brain import captions, config, reflex

        acted: list[dict] = []
        statuses: list[tuple[str, str]] = []

        class FailingObsHands:
            async def observe(self, **kw):
                raise RuntimeError("display offline")

            async def call(self, path, body=None):
                return {"grid": ""}

            async def act(self, op):
                acted.append(dict(op))
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))
                return {"ok": True}

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False)
        f = captions.front(cfg, FailingObsHands(), lambda m: None)

        # 1. Late Live final > 2.5s after halt MUST still be rejected by _speech_start_epoch!
        f.partial("submit order")
        f.halt()
        f.t_halt = time.perf_counter() - 3.0
        revived = []
        f._speech_taken = lambda: revived.append("revived")
        f.heard("submit order")
        self.assertEqual(revived, [])

        # 2. Reflex._do MUST block while _audio_gate is closed and abort on _audio_stopped!
        ref = reflex.Reflex(f, cfg["reflex"], lambda m: None)
        ref.use = {"click", "key"}
        f._audio_stopped = True
        f._audio_gate.clear()
        t_ref = asyncio.create_task(ref._do("key return", 1, time.perf_counter(), {"width": 1000, "height": 1000, "origin_x": 0, "origin_y": 0, "pt_per_px": 1.0}, None, None))
        await asyncio.sleep(0.04)
        self.assertEqual(acted, [])
        f._audio_gate.set()
        await t_ref
        self.assertEqual(acted, [])

        # 3. Active-task classifier timeout at -14 dB MUST fail safe (UNCERTAIN), NEVER BACKGROUND!
        async def timeout_comp(s, u, m):
            raise TimeoutError("slow")
        gate = semantic_gate.SemanticGate(timeout_comp)
        v_q = await gate.classify_turn("stop", active_task="placing order", acoustic_rel_db=-14.0)
        self.assertTrue(v_q.uncertain)
        self.assertEqual(v_q.intent, "UNCERTAIN")

        # 4. Append type verification MUST reject '12' matching '1200', and check enter=True when value readable!
        _, bad_app = await f._effect({"op": "type", "text": "12", "replace": False}, {"ok": True, "value": "1200"}, None, None)
        _, bad_ent = await f._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": "99"}, None, None)
        self.assertTrue(bad_app)
        self.assertTrue(bad_ent)

        # 5. WebSocket _op parses string 'false' as False!
        op_ws = f._op("type_text", {"text": "hi", "replace": "false", "enter": "false", "keystrokes": "false"})
        self.assertFalse(op_ws["replace"])
        self.assertFalse(op_ws["enter"])
        self.assertFalse(op_ws["keys"])

        # 6. Double observation failure returns observe_failed=True (never recycles stale pixels) & fail() records error status!
        f.obs = {"app": "Notes", "window": "Stale", "screenshot": {"image": "stale"}}
        obs_fail = await f._observe_safely()
        self.assertTrue(obs_fail.get("observe_failed"))
        self.assertIsNone(obs_fail.get("screenshot"))

        f._last_drive_failed = True
        await f._finish("Permission denied.", seen_done=False)
        self.assertEqual(statuses[-1][0], "error")
        self.assertEqual(f.past, [])

        # 7. Echo expiry: _recent_last_said() returns "" after 4s so SemanticGate does NOT drop reply!
        f.last_said = "Should I cancel the order?"
        f.last_said_at = time.perf_counter() - 6.0
        f.speaking = False
        self.assertEqual(f._recent_last_said(), "")

    async def test_codex_r3_eight_regressions(self):
        """Regression guard for every Codex R3 edge case (0% regression)."""
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from glide_brain import asr, captions, config, reflex

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        acted = []
        statuses = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # 1. Listener.reset_stream() isolates pre-halt stream so late finals at any delay are dropped.
        created = []

        class FakeStream:
            def __init__(self, cfg_, corp, on_p, on_f):
                self.on_p = on_p
                self.on_f = on_f
                self.ended = False
                self.ended_ms = 0
                self.error = None
                self._done = asyncio.Event()
                created.append(self)

            def start(self):
                return self

            def feed(self, pcm):
                pass

            def end(self):
                self.ended = True
                self._done.set()

            async def wait(self, timeout=None):
                await self._done.wait()

        finals = []
        with patch.object(asr, "Stream", FakeStream):
            lst = asr.Listener({}, dict, lambda: None, lambda t: None, finals.append, log=lambda m: None)
            lst.start()
            old_s = created[0]
            lst.reset_stream()
            new_s = created[1]
            self.assertTrue(old_s.ended)
            old_s.on_f("press return")
            self.assertEqual(finals, [])
            new_s.on_f("new command")
            self.assertEqual(finals, ["new command"])
            lst.stop()

        # 2. Standalone CaptionFront halt() cancels QUIET_S timer & discards pre-halt late final even >6s later.
        f = captions.front(cfg, MockHands(), lambda m: None)
        revived = []
        f._speech_taken = lambda: revived.append(f._effective_caption())
        f.partial("press")
        f.halt()
        self.assertIsNone(f.lost)
        f.t_halt -= 7.0
        f.heard("press return")
        self.assertEqual(revived, [])

        # 3. Reflex._do re-checks gate in a while loop across SIDE_TALK + same-tick call_soon(partial, 'stop').
        f.task_open = True
        f.request = "navigate"
        f._audio_stopped = False
        f._speech_frozen = True
        f._audio_gate.clear()
        f.exec_task = asyncio.create_task(asyncio.sleep(5))
        ref = reflex.Reflex(f, cfg["reflex"], lambda m: None)
        ref.use = {"key", "click"}
        shot = {"width": 800, "height": 600, "origin_x": 0.0, "origin_y": 0.0, "pt_per_px": 1.0}
        t_ref = asyncio.create_task(ref._do("KEY return", 1, time.perf_counter(), shot, None, None))
        await asyncio.sleep(0.01)
        asyncio.get_running_loop().call_soon(f.partial, "stop")
        f._audio_gate.set()
        await asyncio.sleep(0.03)
        self.assertEqual(acted, [])
        f.halt()
        await t_ref
        self.assertEqual(acted, [])
        f.exec_task.cancel()
        await asyncio.gather(f.exec_task, return_exceptions=True)

        # 4. Nested CORRECTION -> QUESTION -> STOP preempts detour immediately and drops queued correction.
        f2 = captions.front(cfg, MockHands(), lambda m: None)
        f2.task_open = True
        f2.request = "Draft order"
        f2.exec_task = asyncio.create_task(asyncio.sleep(5))
        detour_started = asyncio.Event()
        detour_cancelled = asyncio.Event()

        async def slow_detour(q):
            detour_started.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                detour_cancelled.set()
                raise
            return "Fifty four."

        async def fake_classify(txt, **kw):
            from glide_brain.semantic_gate import TurnVerdict
            if "stop" in txt.lower():
                return TurnVerdict(intent="STOP", addressed=True)
            if "?" in txt:
                return TurnVerdict(intent="QUESTION", addressed=True)
            return TurnVerdict(intent="CORRECTION", addressed=True)

        f2._answer_detour_now = slow_detour
        f2._classify_utterance = fake_classify
        f2.partial("change")
        f2.heard("change price to 53.10")
        f2.partial("what")
        f2.heard("what is the price?")
        await asyncio.wait_for(detour_started.wait(), timeout=1.0)
        t0 = time.perf_counter()
        f2.partial("stop")
        f2.heard("stop")
        await asyncio.wait_for(detour_cancelled.wait(), timeout=0.5)
        self.assertLess(time.perf_counter() - t0, 0.4)
        self.assertTrue(f2._audio_stopped)
        f2.exec_task.cancel()
        await asyncio.gather(f2.exec_task, return_exceptions=True)

        # 5. Type with enter=True MUST reject empty / whitespace-only pre-Enter value.
        for empty_val in ("", "   "):
            _, bad = await f._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": empty_val}, None, None)
            self.assertTrue(bad)

        # 6. reset() clears AudioFeedReader in-memory speech_log so audio_feed.summary() never leaks.
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "feed.jsonl"
            p.write_text("")
            f3 = captions.front(cfg, MockHands(), lambda m: None, audio_feed_path=p)
            p.write_text(json.dumps({"kind": "speech", "text": "old private memo", "t": 1.0, "final": True}) + "\n")
            f3.audio_feed.sync()
            self.assertIn("old private memo", f3.audio_feed.summary())
            await f3.reset()
            self.assertEqual(f3.audio_feed.summary(), "")
            self.assertEqual(f3.audio_feed.read(), [])

        # 7. Utterance.finish() preserves trailing top-level text suffix beyond shorter utterances.
        pkt = {"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 100, "definite": True}], "text": "buy 100 do not send"}

        async def _frames():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST)

        utt = asr.Utterance(cfg, None, lambda t: None)
        await utt.stream._read(_frames())
        utt.stream.feed = lambda b: None
        utt.stream.end = lambda: None

        async def _noop_wait(timeout=8):
            return None

        utt.stream.wait = _noop_wait
        self.assertEqual(await utt.finish(), "buy 100 do not send")

        # 8. Unbacked 0-step bare done MUST still be rejected even after 8 wait turns.
        f4 = captions.front(cfg, MockHands(), lambda m: None)
        f4.t_stop = time.perf_counter()
        looks_seen = 0

        async def wait_then_bare_done(*a, **kw):
            nonlocal looks_seen
            looks_seen += 1
            if looks_seen <= 8:
                return {"actions": [{"type": "wait", "ms": 1}]}
            return {"actions": [{"type": "done", "say": "Saved"}]}

        f4.precise.act = wait_then_bare_done
        f4.precise.stuck = lambda: False
        f4.precise.last_note = ""
        f4.precise.last_usage = {}
        finished, _ = await f4._drive("Fill ticket", 0)
        self.assertTrue(finished.startswith("Repeated identical screen states"))
        self.assertEqual(f4.steps, [])

    async def test_codex_r4_hardening_regressions(self):
        """Regression guard for Codex R4 adversarial probes (Repeat race, 400-char AX, ASR packets, echo expiry, reset recall, multi-correction)."""
        import json
        from glide_brain import asr, captions, config, gemini_live, realtime, reflex

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        acted = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                acted.append(op)
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                pass

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        f = captions.front(cfg, MockHands(), lambda m: None)

        # 1. Repeat.run() MUST NOT dispatch when gate is re-closed on the same tick.
        f._audio_stopped = False
        f._audio_gate.clear()
        rep = reflex.Repeat(f, {"do": {"type": "key", "combo": "return"}, "every_ms": 50, "times": 1}, "Return")
        t_rep = asyncio.create_task(rep.run())
        await asyncio.sleep(0.01)
        asyncio.get_running_loop().call_soon(f._audio_gate.clear)
        f._audio_gate.set()
        await asyncio.sleep(0.02)
        self.assertEqual(acted, [])
        f._audio_stopped = True
        f._audio_gate.set()
        await t_rep
        self.assertEqual(acted, [])

        # 2. Exact 400-char AX verification rejects mutations at chars 396-400 & 395-char truncation.
        want400 = "a" * 399 + "1"
        _, dead_bad = await f._effect({"op": "type", "text": want400, "replace": True, "enter": True}, {"ok": True, "value": "a" * 399 + "9"}, None, None)
        _, dead_trunc = await f._effect({"op": "type", "text": want400, "replace": True, "enter": True}, {"ok": True, "value": want400[:395]}, None, None)
        _, dead_ok = await f._effect({"op": "type", "text": want400, "replace": True, "enter": True}, {"ok": True, "value": want400}, None, None)
        self.assertTrue(dead_bad)
        self.assertTrue(dead_trunc)
        self.assertFalse(dead_ok)

        # 3. reset() clears recall_context and rotates listener hook.
        rotated = []
        f._on_halt = lambda: (rotated.append(1) or True)
        f.recall_context = ("old private memo", [])
        await f.reset()
        self.assertIsNone(f.recall_context)
        self.assertEqual(len(rotated), 1)

        # 4. Multi-correction preserves 4000-char constraints at offset 2500 across repeated updates.
        orig = ("a" * 2500 + " DRAFT ONLY, NEVER SUBMIT. ").ljust(4000, "z")
        g1 = realtime.RealtimeFront._cut_into(orig, "change price to 53.10")
        g2 = realtime.RealtimeFront._cut_into(g1, "set quantity to 46")
        self.assertIn("DRAFT ONLY, NEVER SUBMIT.", g2)
        self.assertIn("53.10", g2)
        self.assertIn("46", g2)

        # 5. ASR packet merging handles numeric expansion, repunctuation, split segments, and unfinished suffixes.
        cases = [
            (
                [{"utterances": [{"text": "buy 10", "start_time": 10, "end_time": 100, "definite": True}]}, {"text": "buy 100 do not send"}],
                "buy 100 do not send",
            ),
            (
                [{"utterances": [{"text": "buy 100.", "start_time": 10, "end_time": 100, "definite": True}], "text": "buy 100, do not send"}],
                "buy 100, do not send",
            ),
            (
                [{"utterances": [{"text": "buy", "start_time": 0, "end_time": 10, "definite": True}]}, {"utterances": [{"text": "100", "start_time": 10, "end_time": 100, "definite": True}], "text": "buy 100 do not send"}],
                "buy 100 do not send",
            ),
            (
                [{"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 100, "definite": True}, {"text": "do not", "start_time": 100, "end_time": 135, "definite": False}], "text": "buy 100 do not send"}],
                "buy 100 do not send",
            ),
        ]
        for pkts, expected in cases:
            async def _frames(ps=pkts):
                for idx, p in enumerate(ps):
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": p}).encode(), asr._LAST if idx == len(ps) - 1 else 0)

            utt = asr.Utterance(cfg, None, lambda t: None)
            await utt.stream._read(_frames())
            utt.stream.feed = lambda b: None
            utt.stream.end = lambda: None

            async def _noop_wait(timeout=8):
                return None

            utt.stream.wait = _noop_wait
            self.assertEqual(await utt.finish(), expected)

        # 6. GeminiLiveFront respects 4s echo expiry via _recent_last_said().
        cfg_g = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg_g["realtime"].update(model="gemini-4-live", speak=False, stream=False, verify=False, prewarm=False)
        gf = gemini_live.GeminiLiveFront(cfg_g, MockHands(), lambda m: None)
        gf.last_said = "Stop immediately"
        gf.last_said_at = time.perf_counter() - 6.0
        gf.speaking = False
        gf.asked = False
        self.assertEqual(gf._recent_last_said(), "")

    async def test_codex_r5_edge_regressions(self):
        """Regression guard for Codex R5 adversarial probes (native commit/Gemini STOP, detour timeout, focused/refused unmet, ASR partial tail)."""
        import json
        from types import SimpleNamespace
        from glide_brain import asr, captions, config, gemini_live, realtime

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        acted = []
        statuses = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                acted.append(op)
                return {"ok": False, "error": "refused: macOS permission prompt"}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # 1. Native RealtimeFront discards delayed pre-STOP commit without reviving!
        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf.ws = SimpleNamespace()
        await rf._on_event({"type": "input_audio_buffer.speech_started"})
        rf.halt()
        await rf._on_event({"type": "input_audio_buffer.committed"})
        self.assertTrue(rf._audio_stopped)
        self.assertEqual(rf.ask_n, 0)

        # 2. GeminiLiveFront replies "Stopped" to delayed toolCall after halt() without restarting!
        cfg_g = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg_g["realtime"].update(model="gemini-4-live", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        gf = gemini_live.GeminiLiveFront(cfg_g, MockHands(), lambda m: None)
        gf.request = "Press Return"
        gf.halt()
        await gf._on_gemini_event({"toolCall": {"functionCalls": [{"id": "old", "name": "scroll", "args": {"dy": -5}}]}})
        self.assertTrue(gf._audio_stopped)
        self.assertEqual(acted, [])

        # 3. Focused-field type refusal & early done MUST NOT claim done/Saved with 0 succeeded steps!
        rf2 = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf2.ws = SimpleNamespace()
        rf2.t_stop = rf2.t_task = time.perf_counter()
        rf2.task_open = True
        rf2.asked_turn = rf2.turn = 1
        rf2.request = "Fill ticket with 12"
        rf2.precise.stuck = lambda: False
        rf2.precise.last_note = ""
        rf2.precise.last_usage = {}
        calls_seen = 0

        async def _fail_after_done(*a, **kw):
            nonlocal calls_seen
            calls_seen += 1
            if calls_seen == 1:
                return {"actions": [{"type": "done", "say": "Saved"}]}
            return {"actions": [{"type": "fail", "say": "Cannot type"}]}

        rf2.precise.act = _fail_after_done
        await rf2._execute(
            [
                {"name": "done", "call_id": "d1", "arguments": '{"say":"Saved"}'},
                {"name": "type_text", "call_id": "t1", "arguments": '{"text":"12","replace":true,"enter":true}'},
            ],
            "",
        )
        self.assertEqual(statuses[-1][0], "error")
        self.assertEqual(rf2.past, [])

        # 4. ASR terminal packet with definite + unfinished partial and NO top-level text preserves both!
        for pkts in (
            [{"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 100, "definite": True}, {"text": "do not send", "start_time": 100, "end_time": 240, "definite": False}]}],
            [{"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 100, "definite": True}]}, {"utterances": [{"text": "do not send", "start_time": 100, "end_time": 240, "definite": False}]}, {}],
        ):
            async def _frames(ps=pkts):
                for idx, p in enumerate(ps):
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": p}).encode(), asr._LAST if idx == len(ps) - 1 else 0)

            utt = asr.Utterance(cfg, None, lambda t: None)
            await utt.stream._read(_frames())
            utt.stream.feed = lambda b: None
            utt.stream.end = lambda: None

            async def _noop_wait(timeout=8):
                return None

            utt.stream.wait = _noop_wait
            self.assertEqual(await utt.finish(), "buy 100 do not send")

    async def test_codex_r6_final_regressions(self):
        """Regression guard for Codex R6 final probes (single-packet ASR prefix+prohibition, unreadable enter=True fail-closed, tool-less WS text handoff)."""
        import json
        from types import SimpleNamespace
        from glide_brain import asr, config, realtime

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        statuses = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # 1. Single terminal ASR packet carrying definite prefix + cumulative prohibition emits ONE authoritative callback!
        pkt = {"utterances": [{"text": "press return", "start_time": 10, "end_time": 100, "definite": True}], "text": "press return do not send"}

        async def _frames():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST)

        finals = []
        s = asr.Stream(cfg, None, lambda t: None, finals.append)
        await s._read(_frames())
        self.assertEqual(finals, ["press return do not send"])

        # 2. executor._effect fails closed (dead=True) when enter=True and AX field value is unreadable (None).
        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        _, dead_none = await rf._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": None}, None, None)
        self.assertTrue(dead_none)

        # 3. Tool-less native WS text reply for an open action task hands off to visual driver instead of claiming done!
        rf.ws = SimpleNamespace()
        rf.t_stop = rf.t_task = time.perf_counter()
        rf.task_open = True
        rf.asked_turn = rf.turn = 1
        rf.request = "Fill ticket with 12"
        rf.precise.stuck = lambda: False
        rf.precise.last_note = ""
        rf.precise.last_usage = {}
        rf.precise.act = lambda *a, **kw: asyncio.sleep(0, result={"actions": [{"type": "fail", "say": "Cannot type"}]})
        await rf._execute([], "I filled the ticket with 12 and saved it.")
        self.assertEqual(statuses[-1][0], "error")
        self.assertEqual(rf.past, [])

    async def test_codex_r7_final_regressions(self):
        """Regression guard for Codex R7 probes (ASR result-list split & PTT shortened segment, empty-clear & non-secure mask, mixed WS completion+question)."""
        import json
        from types import SimpleNamespace
        from glide_brain import asr, config, realtime, text_utils

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        statuses = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # 1. ASR terminal frame with result list [prefix_dict, top_dict] emits ONE combined callback.
        payload = [{"utterances": [{"text": "press return", "start_time": 10, "end_time": 100, "definite": True}]}, {"text": "press return do not send"}]

        async def _frames_split():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": payload}).encode(), asr._LAST)

        finals = []
        s = asr.Stream(cfg, None, lambda t: None, finals.append)
        await s._read(_frames_split())
        self.assertEqual(finals, ["press return do not send"])

        # 2. ASR terminal shortened segment does NOT corrupt PTT when authoritative top-level text holds prohibition.
        pkts = [
            {"text": "press return do not send", "utterances": [{"text": "press return do not send", "start_time": 10, "end_time": 100, "definite": True}]},
            {"text": "press return do not send", "utterances": [{"text": "press return", "start_time": 10, "end_time": 100, "definite": True}]},
        ]

        async def _frames_rev():
            for idx, p in enumerate(pkts):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": p}).encode(), asr._LAST if idx == len(pkts) - 1 else 0)

        utt = asr.Utterance(cfg, None, lambda t: None)
        await utt.stream._read(_frames_rev())
        utt.stream.feed = lambda b: None
        utt.stream.end = lambda: None

        async def _noop_wait(timeout=8):
            return None

        utt.stream.wait = _noop_wait
        self.assertEqual(await utt.finish(), "press return do not send")

        # 3. Non-secure '*' or length-mismatched mask NEVER passes is_masked_password; empty replace checks field cleared.
        self.assertFalse(text_utils.is_masked_password("*", "12", secure=False))
        self.assertFalse(text_utils.is_masked_password("*", "*.example.com", secure=False))
        self.assertFalse(text_utils.is_masked_password("\u2022", "myPass99", secure=True))
        self.assertTrue(text_utils.is_masked_password("\u2022" * 8, "myPass99", secure=True))
        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        _, dead_stale = await rf._effect({"op": "type", "text": "", "replace": True, "enter": True}, {"ok": True, "value": "stale text", "secure": False}, None, None)
        _, dead_star = await rf._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": "*", "secure": False}, None, None)
        self.assertTrue(dead_stale)
        self.assertTrue(dead_star)

        # 4. Mixed WS completion claim + trailing question AND late-caption empty-request narration both hand off to _take_over.
        for reply, req in (
            ("I filled the ticket with 12 and saved it. Anything else?", "Fill ticket with 12"),
            ("Saved. Would you like the confirmation number?", "Fill ticket with 12"),
            ("I filled the ticket with 12 and saved it.", ""),
        ):
            statuses.clear()
            rf2 = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
            rf2.ws = SimpleNamespace()
            rf2.t_stop = rf2.t_task = time.perf_counter()
            rf2.task_open = True
            rf2.asked_turn = rf2.turn = 1
            rf2.request = req
            rf2.precise.stuck = lambda: False
            rf2.precise.last_note = ""
            rf2.precise.last_usage = {}
            rf2.precise.act = lambda *a, **kw: asyncio.sleep(0, result={"actions": [{"type": "fail", "say": "Cannot type"}]})
            await rf2._execute([], reply)
            self.assertEqual(statuses[-1][0], "error", reply)
            self.assertEqual(rf2.past, [])

    async def test_codex_r8_final_regressions(self):
        """Regression guard for Codex R8 probes (Live terminal partial flush, short secure mask + append + 401-space parity, WS correction/checker fail-closed)."""
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from glide_brain import asr, config, realtime, semantic_gate

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        statuses = []
        spoken = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # 1. Live Stream (flush_partial_on_last=True) combines terminal definite + partial without top-level text!
        pkt = {"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 100, "definite": True}, {"text": "do not send", "start_time": 100, "end_time": 240, "definite": False}]}

        async def _frames():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST)

        finals = []
        s = asr.Stream(cfg, None, lambda t: None, finals.append)
        s.flush_partial_on_last = True
        await s._read(_frames())
        self.assertEqual(finals, ["buy 100 do not send"])

        # 2. Executor rejects short secure mask '* ' vs '*', unchanged append '9912', and requires native verified=True beyond 400 chars!
        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        _, dead_sec = await rf._effect({"op": "type", "text": "* ", "replace": True, "enter": True}, {"ok": True, "value": "*", "secure": True}, None, None)
        _, dead_app = await rf._effect({"op": "type", "text": "12", "replace": False, "enter": True}, {"ok": True, "value": "9912", "before": "9912"}, None, None)
        want401 = ("a" * 399) + " 1"
        _, dead_401 = await rf._effect({"op": "type", "text": want401, "replace": True, "enter": True}, {"ok": True, "value": want401[:400], "secure": False}, None, None)
        _, dead_401_v = await rf._effect({"op": "type", "text": want401, "replace": True, "enter": True}, {"ok": True, "value": want401[:400], "secure": False, "verified": True}, None, None)
        self.assertTrue(dead_sec)
        self.assertTrue(dead_app)
        self.assertTrue(dead_401)
        self.assertFalse(dead_401_v)

        # 3. WS question-phrased completion claim fails CLOSED on string "false", missing key, and timeout; succeeds on boolean True!
        for chk_res, expect_err in (
            ({"clarifying_question_only": "false"}, True),
            ({}, True),
            (TimeoutError("slow"), True),
            ({"clarifying_question_only": True}, False),
        ):
            statuses.clear()
            rf2 = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
            rf2.ws = SimpleNamespace()
            rf2.t_stop = rf2.t_task = time.perf_counter()
            rf2.task_open = True
            rf2.asked_turn = rf2.turn = 1
            rf2.request = "Fill ticket with 12"
            rf2.precise.stuck = lambda: False
            rf2.precise.last_note = ""
            rf2.precise.last_usage = {}
            rf2.precise.act = AsyncMock(return_value={"actions": [{"type": "fail", "say": "Cannot type"}]})
            if isinstance(chk_res, Exception):
                rf2.checker.json = AsyncMock(side_effect=chk_res)
            else:
                rf2.checker.json = AsyncMock(return_value=chk_res)
            await rf2._execute([], "Which ticket?")
            self.assertEqual(statuses[-1][0], "error" if expect_err else "done", chk_res)

        # 4. Mid-task CORRECTION with tool-less WS text reply MUST NOT emit done or speak fake save claim before _pick_up!
        statuses.clear()
        spoken.clear()
        rf3 = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf3.ws = SimpleNamespace()
        rf3.t_stop = rf3.t_task = time.perf_counter()
        rf3.task_open = True
        rf3.request = "Prepare ticket with 8"
        rf3.set_aside = {k: getattr(rf3, k) for k in rf3.TASK}
        rf3.said = "Actually fill the ticket with 12 and save it."
        rf3._classify_utterance = AsyncMock(return_value=semantic_gate.TurnVerdict("CORRECTION", True))
        rf3.speak = AsyncMock(side_effect=spoken.append)
        rf3._take_over = AsyncMock()
        await rf3._execute([], "I filled the ticket with 12 and saved it.")
        self.assertNotIn(("done", "I filled the ticket with 12 and saved it."), statuses)
        self.assertEqual(spoken, [])
        self.assertEqual(rf3._take_over.await_count, 1)

    async def test_codex_r9_final_regressions(self):
        """Regression guard for Codex R9 probes (reused _preclassified CORRECTION verdict, no conflicting override)."""
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from glide_brain import config, realtime, semantic_gate, text_utils

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        statuses = []
        spoken = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        # Reuse stored _preclassified CORRECTION verdict even if a second classify call would contradict it!
        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf.ws = SimpleNamespace()
        rf.turn = 3
        rf.t_stop = rf.t_task = time.perf_counter()
        rf.task_open = True
        rf.request = "Prepare ticket with 8"
        rf.set_aside = {k: getattr(rf, k) for k in rf.TASK}
        rf.said = "Actually fill the ticket with 12 and save it."
        rf._preclassified = (3, semantic_gate.TurnVerdict("CORRECTION", True))
        rf._preclassified_text = text_utils.bare_alnum(rf.said)
        rf._classify_utterance = AsyncMock(return_value=semantic_gate.TurnVerdict("QUESTION", True))
        rf.speak = AsyncMock(side_effect=spoken.append)
        rf._take_over = AsyncMock()
        await rf._execute([], "I filled the ticket with 12 and saved it.")
        self.assertEqual(rf._classify_utterance.await_count, 0)
        self.assertNotIn(("done", "I filled the ticket with 12 and saved it."), statuses)
        self.assertEqual(spoken, [])
        self.assertEqual(rf._take_over.await_count, 1)

        # Late ASR revision changing a partial QUESTION into a final CORRECTION MUST re-classify & suppress fake save!
        statuses.clear()
        spoken.clear()
        rf2 = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf2.ws = SimpleNamespace()
        rf2.turn = 4
        rf2.t_stop = rf2.t_task = time.perf_counter()
        rf2.task_open = True
        rf2.request = "Prepare ticket with 8"
        rf2.set_aside = {k: getattr(rf2, k) for k in rf2.TASK}
        rf2._preclassified = (4, semantic_gate.TurnVerdict("QUESTION", True))
        rf2._preclassified_text = text_utils.bare_alnum("What is the current price?")
        rf2.said = "What is the current price? Actually fill the ticket with 12 and save it."
        rf2._classify_utterance = AsyncMock(return_value=semantic_gate.TurnVerdict("CORRECTION", True))
        rf2.speak = AsyncMock(side_effect=spoken.append)
        rf2._take_over = AsyncMock()
        await rf2._execute([], "I filled the ticket with 12 and saved it.")
        self.assertEqual(rf2._classify_utterance.await_count, 1)
        self.assertNotIn(("done", "I filled the ticket with 12 and saved it."), statuses)
        self.assertEqual(spoken, [])
        self.assertEqual(rf2._take_over.await_count, 1)

        # Secure field with enter=True and no native verified=True MUST fail closed in Python _effect too!
        _, dead_sec_unv = await rf._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": "\u2022\u2022", "secure": True}, None, None)
        _, dead_sec_ver = await rf._effect({"op": "type", "text": "12", "replace": True, "enter": True}, {"ok": True, "value": "\u2022\u2022", "secure": True, "verified": True}, None, None)
        _, dead_sec_noent_unv = await rf._effect({"op": "type", "text": "12", "replace": True, "enter": False}, {"ok": True, "value": "\u2022\u2022", "before": "\u2022\u2022", "secure": True}, None, None)
        self.assertTrue(dead_sec_unv)
        self.assertFalse(dead_sec_ver)
        self.assertTrue(dead_sec_noent_unv)

    async def test_codex_r10_final_regressions(self):
        """Regression guards for Codex R10 blockers (#12 reconnect, #13 successive PTT, #3 chat reopen, #14 late STOP)."""
        import json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch
        from glide_brain import asr, config, realtime, semantic_gate, text_utils

        # 1. Listener.speech_pending stays True across transient drop & replay window:
        #    verbal interrupted partial -> calls on_speech_lost (NEVER on_settled!);
        #    nonverbal/silent drop -> calls on_settled cleanly!
        settled = asyncio.Event()
        lost = asyncio.Event()
        streams = []

        class FakeStream:
            def __init__(self, cfg, corpus, on_partial, on_final):
                self.on_partial = on_partial
                self.on_final = on_final
                self.partial = ""
                self.ended_ms = 0
                self.error = None
                self.done = asyncio.Event()
                self.fed = []
                streams.append(self)

            def start(self):
                return self

            def feed(self, pcm):
                self.fed.append(pcm)

            def end(self):
                self.done.set()

            async def wait(self, timeout=0):
                await self.done.wait()

        with patch.object(asr, "Stream", FakeStream), patch.object(asr.Listener, "REPLAY_SETTLE_S", 0.12), patch.object(asr.Listener, "REPLAY_CONNECT_CAP_S", 0.18):
            li = asr.Listener({}, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None)
            li.on_settled = settled.set
            li.on_speech_lost = lost.set
            li.start()
            li.feed(b"a" * 3200)
            streams[0].partial = "do not send"
            streams[0].on_partial("do not send")
            self.assertTrue(li.speech_pending)
            # Trigger transient drop during verbal partial
            streams[0].error = "connection reset"
            streams[0].done.set()
            await asyncio.sleep(0.03)
            self.assertTrue(li._reconnecting)
            self.assertTrue(li.speech_pending)
            # After reconnect (0.15s) -> still speech_pending; timeout MUST call on_speech_lost (NEVER on_settled!)
            await asyncio.wait_for(lost.wait(), timeout=0.8)
            self.assertFalse(settled.is_set())
            self.assertFalse(li.speech_pending)
            # Nonverbal '...' drop MUST settle via on_settled (NOT on_speech_lost!)
            lost.clear()
            streams[-1].partial = "..."
            streams[-1].on_partial("...")
            streams[-1].error = "connection reset"
            streams[-1].done.set()
            await asyncio.wait_for(settled.wait(), timeout=1.2)
            self.assertFalse(lost.is_set())
            self.assertFalse(li.speech_pending)
            li.stop()

        # 2. Late ASR revision changing a partial QUESTION into a STOP MUST halt immediately (no _pick_up)!
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        statuses = []
        spoken = []

        class MockHands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": [], "screenshot": {"image": "AA", "width": 800, "height": 600, "pt_per_px": 1.0, "origin_x": 0.0, "origin_y": 0.0}}

            async def act(self, op):
                return {"ok": True}

            async def status(self, state, text="", steps=None):
                statuses.append((state, text))

            async def call(self, path, body=None):
                return {}

            async def note(self, text):
                pass

        rf = realtime.RealtimeFront(cfg, MockHands(), lambda m: None)
        rf.ws = SimpleNamespace()
        rf.turn = 5
        rf.t_stop = rf.t_task = time.perf_counter()
        rf.task_open = True
        rf.request = "Prepare ticket with 8"
        rf.set_aside = {k: getattr(rf, k) for k in rf.TASK}
        rf._preclassified = (5, semantic_gate.TurnVerdict("QUESTION", True))
        rf._preclassified_text = text_utils.bare_alnum("What is the current price?")
        rf.said = "What is the current price? No wait, stop everything!"
        rf._classify_utterance = AsyncMock(return_value=semantic_gate.TurnVerdict("STOP", True))
        rf.speak = AsyncMock(side_effect=spoken.append)
        rf._take_over = AsyncMock()
        await rf._execute([], "The price is blank.")
        self.assertEqual(rf._classify_utterance.await_count, 1)
        self.assertIn(("stopped", "Stopped"), statuses)
        self.assertEqual(spoken, [])
        self.assertEqual(rf._take_over.await_count, 0)

    async def test_r15_capture_timeline_and_post_replay_speech_loss(self):
        """Exact PCM capture timeline preserves pre-drop order across replays and fails closed on post-replay fresh speech."""
        from glide_brain import asr, config
        from unittest.mock import patch

        # 1. Exact byte-offset span slicing & boundary lookup
        sliced = asr._slice_spans([(0, 1), (12800, 2), (25600, 3)], 16000, 32000)
        self.assertEqual(sliced, [(0, 2), (9600, 3)])

        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.record_seq(25600, 1)  # 0..800ms -> seq 1
        s.record_seq(19200, 3)  # 800..1400ms -> seq 3
        self.assertEqual(s.seq_at_ms(0, 500), 1)
        self.assertEqual(s.seq_at_ms(0, 800), 1)
        self.assertEqual(s.seq_at_ms(810, 1400), 3)
        self.assertEqual(s.seq_at_ms(None, None), 3)

        # 2. Fresh verbal speech after pre-drop boundary declares pre-drop verbal speech lost immediately
        _real_seq_at_ms = asr.Stream.seq_at_ms
        lost_events = []
        finals = []
        streams = []

        class FakeStream:
            def __init__(self, cfg, corpus, on_partial, on_final):
                self.on_partial = on_partial
                self.on_final = on_final
                self.partial = ""
                self._partial_start_ms = None
                self._partial_end_ms = 0
                self._last_final_was_earlier_rev = False
                self._last_final_start_ms = None
                self._last_final_end_ms = None
                self.ended_ms = 0
                self.replay_ms = 0
                self.pre_drop_ms = 0
                self._seq_spans = []
                self._fed_bytes = 0
                self.error = None
                self.done = asyncio.Event()
                self.on_replay_sent = lambda: None
                streams.append(self)

            def start(self):
                return self

            def feed(self, pcm):
                pass

            def end(self):
                self.done.set()

            async def wait(self, timeout=0):
                await self.done.wait()

            def seq_at_ms(self, st_ms, et_ms):
                return _real_seq_at_ms(self, st_ms, et_ms)

        with patch.object(asr, "Stream", FakeStream), patch.object(asr.Listener, "REPLAY_SETTLE_S", 1.5):
            li = asr.Listener({}, dict, lambda: None, lambda t: None, finals.append, lambda m: None)
            li.on_speech_lost = lambda cut=None: lost_events.append((cut, len(finals)))
            li.start()
            li.feed(b"a" * 16000, seq=1)  # 500ms pre-drop (seq=1)
            streams[0].partial = "do not"
            streams[0].on_partial("do not")
            # Drop stream 0 and feed 200ms during backoff (seq=2)
            streams[0].error = "connection reset"
            streams[0].done.set()
            await asyncio.sleep(0.03)
            self.assertTrue(li._reconnecting)
            li.feed(b"z" * 6400, seq=2)  # 200ms backoff audio (seq=2)
            await asyncio.sleep(0.20)
            self.assertEqual(len(streams), 2)
            s1 = streams[1]
            self.assertEqual(s1.pre_drop_ms, 500)
            self.assertEqual(s1.replay_ms, 700)
            self.assertEqual(s1.seq_at_ms(0, 500), 1)
            self.assertEqual(s1.seq_at_ms(500, 700), 2)
            # Fresh post-drop unrelated final starting at 500ms (>= pre_drop_ms) MUST emit speech_lost(1) BEFORE on_final!
            s1._last_final_start_ms = 500
            s1._last_final_end_ms = 700
            s1.on_final("nice weather today")
            self.assertEqual(lost_events, [(1, 0)])
            self.assertEqual(li.last_lost_cutoff, 1)
            self.assertEqual(finals, ["nice weather today"])
            li.stop()

    async def test_r16_whitespace_exact_keepalive_and_terminal_timing(self):
        """Exact whitespace replacement/append verification, keepalive wire->captured offset, terminal timing, and padded-end start lookup."""
        from glide_brain import asr, config, realtime, __main__ as svc

        # 1. Exact whitespace verification in executor fallback (reject space vs tab, indentation changes, wrong whitespace append)
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": []}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        rf = realtime.RealtimeFront(cfg, _Hands(), lambda m: None)
        _, dead_tsv = await rf._effect({"op": "type", "text": "A\tB", "replace": True, "enter": True}, {"ok": True, "value": "A B", "secure": False}, None, None)
        _, ok_tsv = await rf._effect({"op": "type", "text": "A\tB", "replace": True, "enter": True}, {"ok": True, "value": "A\tB", "secure": False}, None, None)
        _, dead_indent = await rf._effect({"op": "type", "text": "archive()", "replace": True, "enter": True}, {"ok": True, "value": "    archive()", "secure": False}, None, None)
        _, ok_crlf = await rf._effect({"op": "type", "text": "a\r\nb", "replace": True, "enter": True}, {"ok": True, "value": "a\nb", "secure": False}, None, None)
        _, dead_ws_app = await rf._effect({"op": "type", "text": "   ", "replace": False, "enter": True}, {"ok": True, "value": "   foobar", "before": "   foo", "secure": False}, None, None)
        _, ok_ws_app = await rf._effect({"op": "type", "text": "   ", "replace": False, "enter": True}, {"ok": True, "value": "   foo   ", "before": "   foo", "secure": False}, None, None)
        self.assertTrue(dead_tsv)
        self.assertFalse(ok_tsv)
        self.assertTrue(dead_indent)
        self.assertFalse(ok_crlf)
        self.assertTrue(dead_ws_app)
        self.assertFalse(ok_ws_app)

        # 2. Stream start-time-first lookup (padded tail), keepalive wire->captured mapping, and terminal frame timing preservation
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.flush_partial_on_last = True
        s._keepalive_spans = [(0, 6400)]
        self.assertEqual(s.wire_ms_to_captured_bytes(1000), 25600)
        s.record_seq(19200, 1)  # 0..600ms -> seq 1
        s.record_seq(6400, 3)   # 600..800ms -> seq 3
        self.assertEqual(s.seq_at_ms(0, 650), 1)   # padded end_time still resolves to utterance start seq 1
        self.assertEqual(s.seq_at_ms(600, 800), 3)

        async def _term_frames():
            payload = {"result": {"text": "nice weather", "utterances": [{"text": "nice weather", "definite": True, "start_time": 1100, "end_time": 1800}]}}
            yield asr._frame(asr._RESPONSE, json.dumps(payload).encode(), asr._LAST)

        await s._read(_term_frames())
        self.assertEqual(s._last_final_start_ms, 1100)
        self.assertEqual(s._last_final_end_ms, 1800)

        # 3. PCM acoustic energy gate distinguishes silence / low floor from speech
        self.assertFalse(svc._pcm_has_energy(bytes(3200)))
        self.assertFalse(svc._pcm_has_energy(b"\x05\x00" * 1600))
        self.assertTrue(svc._pcm_has_energy(b"a" * 3200))

    async def test_r17_exact_append_prefix_continuity_and_interval_spans(self):
        """Exact nonblank append reconstruction, strict prefix continuity, punctuation-free terminal start, and quiet-onset interval spans."""
        from glide_brain import asr, config, realtime

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Work", "window": "Doc", "pid": 42, "elements": []}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        # 1. Exact insertion reconstruction blocks duplicate-masked corrupted appends & accepts CRLF/LF whitespace replacements
        rf = realtime.RealtimeFront(cfg, _Hands(), lambda m: None)
        _, bad_dup = await rf._effect({"op": "type", "text": "A\tB", "replace": False, "enter": False}, {"ok": True, "value": "A\tB\nA B", "before": "A\tB\n", "secure": False}, None, None)
        _, ok_dup = await rf._effect({"op": "type", "text": "A\tB", "replace": False, "enter": False}, {"ok": True, "value": "A\tB\nA\tB", "before": "A\tB\n", "secure": False}, None, None)
        _, ok_ws_lf = await rf._effect({"op": "type", "text": "\r\n\t", "replace": True, "enter": False}, {"ok": True, "value": "\n\t", "secure": False}, None, None)
        self.assertTrue(bad_dup)
        self.assertFalse(ok_dup)
        self.assertFalse(ok_ws_lf)

        # 2. Strict prefix continuity prevents unrelated utterance from inheriting old partial timing
        self.assertTrue(asr._same_utterance_text("press ret", "press return"))
        self.assertFalse(asr._same_utterance_text("do not send", "do you want coffee"))
        self.assertFalse(asr._same_utterance_text("do not send", "nice weather today"))

        # 3. Piecewise-constant interval spans resolve quiet onset after PTT to post-PTT seq and terminal frame skips punctuation start
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.flush_partial_on_last = True
        s.record_seq(19200, 1)  # 0..600ms pre-PTT
        s.mark_event(2)         # PTT seq=2 at 600ms
        s.record_seq(3200, 0)   # 600..700ms quiet onset
        s.record_seq(16000, 3)  # 700..1200ms loud STOP
        self.assertEqual(s.seq_at_ms(650, 1200), 3)
        self.assertEqual(s.seq_at_ms(0, 650), 1)

        async def _punct_term():
            payload = {"result": {"text": "nice weather today", "utterances": [
                {"text": "...", "definite": True, "start_time": 0, "end_time": 700},
                {"text": "nice weather today", "definite": True, "start_time": 1100, "end_time": 1800},
            ]}}
            yield asr._frame(asr._RESPONSE, json.dumps(payload).encode(), asr._LAST)

        await s._read(_punct_term())
        self.assertEqual(s._last_final_start_ms, 1100)

    async def test_r18_word_boundary_marks_and_endonly_whisper(self):
        """Word-boundary utterance continuity rejects prefix collisions, end-only seq_at_ms honors PTT marks, and post-drop bursts block inheritance."""
        from glide_brain import asr, config

        # 1. Word-boundary continuity rejects lexical prefix collisions while allowing whole-word / truncated-final-word completions
        self.assertTrue(asr._same_utterance_text("press ret", "press return"))
        self.assertTrue(asr._same_utterance_text("do not", "do not send"))
        self.assertFalse(asr._same_utterance_text("stop", "stopwatch batteries are dead"))
        self.assertFalse(asr._same_utterance_text("do not send", "did you send a postcard"))

        # 2. End-only seq_at_ms honors PTT event marks (quiet post-PTT speech -> None for fresh allocation)
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.record_seq(19200, 1)  # 0..600ms pre-PTT
        s.mark_event(2)         # PTT seq=2 at 600ms
        s.record_seq(19200, 0)  # 600..1200ms quiet post-PTT speech
        self.assertEqual(s.seq_at_ms(None, 600), 1)
        self.assertIsNone(s.seq_at_ms(None, 1200))
        self.assertEqual(s.seq_at_ms(None, 1200, ignore_marks=True), 1)

        # 3. Post-drop speech burst (>=300ms or silence-separated) blocks partial start inheritance
        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s2.has_pre_drop_bound = True
        s2.pre_drop_ms = 700
        s2.pre_drop_seq = 1
        s2.record_seq(22400, 1)  # 0..700ms pre-drop
        s2.record_seq(3200, 2)   # 100ms ambient hum (not a burst)
        self.assertFalse(s2._has_post_drop_speech_burst())
        s2.record_seq(9600, 2)   # +300ms fresh speech burst
        self.assertTrue(s2._has_post_drop_speech_burst())

    async def test_r19_focus_lost_split_return_terminal_burst_and_multiptt(self):
        """Split Return blocked after type loses focus, terminal top/repeated partial obey burst guard, and multi-PTT uses latest mark."""
        from glide_brain import asr, config, realtime

        # 1. Split type_text(focused=False) blocks subsequent key(combo='return') before physical dispatch
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        acts = []

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "TextField", "name": "Draft", "x": 100, "y": 200}]}

            async def act(self, op):
                acts.append(op)
                if op["op"] == "type":
                    return {"ok": True, "value": "red\nblue", "secure": False, "verified": True, "focused": False}
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        rf = realtime.RealtimeFront(cfg, _Hands(), lambda m: None)
        rf.obs = await rf.hands.observe()
        rf.t_task = rf.t_stop = time.perf_counter()
        ok1, _, dead1 = await rf._perform({"op": "type", "id": 3, "text": "red\nblue", "replace": True, "enter": False}, False)
        ok2, note2, dead2 = await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertTrue(ok1 and not dead1)
        self.assertFalse(ok2)
        self.assertTrue(dead2)
        self.assertIn("focus", note2.lower())
        self.assertEqual([a["op"] for a in acts], ["type"])

        # 2. Terminal top-level text with end_only & repeated identical end-only partial obey burst guard
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.flush_partial_on_last = True
        s.has_pre_drop_bound = True
        s.pre_drop_ms = 700
        s.pre_drop_seq = 1
        s.record_seq(22400, 1)  # 0..700ms
        s.record_seq(12800, 0)  # 700..1100ms silence
        s.record_seq(22400, 2)  # 1100..1800ms fresh burst
        s.partial = "stop"
        s._partial_start_ms = 0
        s._partial_end_ms = 700
        s._max_verbal_partial_end_ms = 700

        async def _dup_endonly_partial():
            payload = {"result": {"utterances": [{"text": "stop", "definite": False, "end_time": 1800}]}}
            yield asr._frame(asr._RESPONSE, json.dumps(payload).encode(), 0)

        await s._read(_dup_endonly_partial())
        self.assertIsNone(s._partial_start_ms)
        self.assertEqual(s._max_verbal_partial_end_ms, 700)

        s.partial = "stop"
        s._partial_start_ms = 0
        s._partial_end_ms = 700

        async def _top_term():
            payload = {"result": {"text": "stop signs are red", "utterances": [{"text": "stop signs are red", "definite": True, "end_time": 1800}]}}
            yield asr._frame(asr._RESPONSE, json.dumps(payload).encode(), asr._LAST)

        await s._read(_top_term())
        self.assertIsNone(s._last_final_start_ms)

        # 3. Multiple PTT marks: end-only post-PTT2 lookup uses the LATEST mark (not PTT1!)
        s3 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s3.record_seq(9600, 1)   # 0..300ms
        s3.mark_event(2)         # PTT #1 at 300ms
        s3.record_seq(9600, 3)   # 300..600ms room tone
        s3.mark_event(4)         # PTT #2 at 600ms
        s3.record_seq(19200, 0)  # 600..1200ms quiet post-PTT2 STOP
        self.assertIsNone(s3.seq_at_ms(None, 1200))
        s3.record_seq(3200, 5)   # 1200..1300ms loud post-PTT2 STOP
        self.assertEqual(s3.seq_at_ms(None, 1300), 5)

    async def test_r20_split_return_straddle_boundary_chat_rev_and_terminal(self) -> None:
        """Split Return forwards field-ownership expectations, straddling speech keeps partial bound,
        delayed quiet speech respects later PTT upper bound, cumulative terminal avoids borrowing
        earlier start_time, and same-slot revision metadata distinguishes in-place edits."""
        from glide_brain import asr, config, realtime

        # 1. Split Return after type(focused=True) forwards expect_focus_id / expect_focus_value;
        #    explicit click clears target expectations so refocus + Return works cleanly.
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        acts = []

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "TextField", "name": "Draft", "x": 100, "y": 200}]}

            async def act(self, op):
                acts.append(dict(op))
                if op["op"] == "type":
                    return {"ok": True, "value": "red\nblue", "secure": False, "verified": True, "focused": True}
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        rf = realtime.RealtimeFront(cfg, _Hands(), lambda m: None)
        rf.obs = await rf.hands.observe()
        rf.t_task = rf.t_stop = time.perf_counter()
        await rf._perform({"op": "type", "id": 3, "text": "red\nblue", "replace": True, "enter": False}, False)
        await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertEqual(acts[-1].get("expect_focus_id"), 3)
        self.assertTrue(acts[-1].get("expect_focused_type"))
        self.assertEqual(acts[-1].get("expect_focus_value"), "red\nblue")

        # Refocus click on same/unscoped field retains expect_focus_value; switching to a different explicit field clears it.
        await rf._perform({"op": "type", "id": 3, "text": "hello", "replace": True, "enter": False}, False)
        await rf._perform({"op": "click", "id": 3}, False)
        await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertTrue(acts[-1].get("expect_focused_type"))
        self.assertEqual(acts[-1].get("expect_focus_value"), "red\nblue")

        await rf._perform({"op": "type", "id": 3, "text": "hello", "replace": True, "enter": False}, False)
        await rf._perform({"op": "click", "id": 4}, False)
        await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertNotIn("expect_focus_id", acts[-1])
        self.assertNotIn("expect_focused_type", acts[-1])

        # 2. Delayed quiet Live speech between two PTT marks is upper-bounded below PTT #2.
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s.record_seq(9600, 1)    # 0..300ms loud Live
        s.mark_event(2)          # PTT #1 at 300ms
        s.record_seq(22400, 0)   # 300..1000ms quiet Live + silence
        s.mark_event(3)          # PTT #2 at 1000ms
        self.assertEqual(s.seq_at_ms(300, 900), 2)
        self.assertEqual(s.seq_at_ms(None, 900), 2)
        # Quiet Live AFTER PTT #2 still gets None (fresh seq > 3).
        s.record_seq(12800, 0)   # 1000..1400ms quiet post-PTT2
        self.assertIsNone(s.seq_at_ms(1050, 1400))
        self.assertIsNone(s.seq_at_ms(None, 1400))

        # 3. Cumulative terminal frame with historical segment + new end-only segment does NOT
        #    borrow the historical start_time = 0.
        finals = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, finals.append)
        s2.flush_partial_on_last = True
        s2.record_seq(19200, 1)  # 0..600ms
        s2.mark_event(2)         # PTT at 600ms
        s2.record_seq(3200, 0)   # 600..700ms silence
        s2.record_seq(19200, 3)  # 700..1300ms fresh prohibition

        async def _cum_frames():
            yield asr._frame(
                asr._RESPONSE,
                json.dumps({"result": {"text": "press left", "utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(),
                0,
            )
            yield asr._frame(
                asr._RESPONSE,
                json.dumps({
                    "result": {
                        "text": "press left do not send",
                        "utterances": [
                            {"text": "press left", "start_time": 0, "end_time": 600, "definite": True},
                            {"text": "do not send", "end_time": 1300, "definite": True},
                        ],
                    }
                }).encode(),
                asr._LAST,
            )

        await s2._read(_cum_frames())
        self.assertEqual(finals, ["press left", "do not send"])
        self.assertIsNone(s2._last_final_start_ms)
        self.assertEqual(s2._last_final_end_ms, 1300)
        self.assertEqual(s2.seq_at_ms(s2._last_final_start_ms, s2._last_final_end_ms), 3)

        # 4. In-place revision sets _last_final_is_slot_rev=True; separate segment sets False.
        rev_flags = []
        s3 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: rev_flags.append((t, s3._last_final_is_slot_rev, s3._last_final_slot_key)))

        async def _rev_frames():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "the press returned", "start_time": 0, "end_time": 800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "separate chatter", "start_time": 800, "end_time": 1200, "definite": True}]}}).encode(), 0)

        await s3._read(_rev_frames())
        self.assertEqual(rev_flags, [
            ("press return", False, ("st", 0)),
            ("the press returned", True, ("st", 0)),
            ("separate chatter", False, ("st", 800)),
        ])

    async def test_r21_submit_combos_retry_guard_legacy_agent_and_terminal_partial_end(self) -> None:
        """Modified submit shortcuts & rejected retries preserve field guard, legacy Agent enforces
        split-Return ownership and never reports done after failure/refusal, and untimed terminal
        final prefers active matching partial end over historical ended_ms."""
        from types import SimpleNamespace
        from glide_brain import agent, asr, config, realtime, text_utils

        # 1. Submit shortcut detector recognizes plain & Cmd/Ctrl Return/Enter, excludes Shift/Alt.
        for c in ("return", "enter", "cmd+return", "cmd+enter", "ctrl+return", "ctrl+enter", "Command+Return"):
            self.assertTrue(text_utils.is_submit_combo(c), c)
        for c in ("shift+return", "alt+return", "cmd+a", "tab", ""):
            self.assertFalse(text_utils.is_submit_combo(c), c)

        # 2. Rejected Return (both Python focus_lost and native error) retains _last_type_target on retry.
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        seen_ops = []

        class _RejectHands:
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "TextField", "name": "Draft", "x": 100, "y": 200}]}

            async def act(self, op):
                seen_ops.append(dict(op))
                if op["op"] == "type":
                    return {"ok": True, "value": "red\nblue", "secure": False, "verified": True, "focused": True}
                if op["op"] == "key" and op.get("expect_focused_type"):
                    return {"ok": False, "error": "keyboard focus left target field before Enter"}
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        rf = realtime.RealtimeFront(cfg, _RejectHands(), lambda m: None)
        rf.obs = await rf.hands.observe()
        rf.t_task = rf.t_stop = time.perf_counter()
        await rf._perform({"op": "type", "id": 3, "text": "red\nblue", "replace": True, "enter": False}, False)
        ok1, _, _ = await rf._perform({"op": "key", "combo": "cmd+return"}, True)
        ok2, _, _ = await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertFalse(ok1)
        self.assertFalse(ok2)
        self.assertEqual(seen_ops[1].get("expect_focus_id"), 3)
        self.assertEqual(seen_ops[2].get("expect_focus_id"), 3)

        # 3. Legacy Agent forwards split-Return ownership and does NOT report done on refusal/failure.
        legacy_acts = []
        legacy_statuses = []

        class _LegacyHands:
            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Draft", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                legacy_statuses.append((state, text))

            async def act(self, op):
                legacy_acts.append(dict(op))
                if op["op"] == "type" and op.get("enter"):
                    return {"ok": False, "error": "refused: this is a macOS permission prompt"}
                if op["op"] == "type":
                    return {"ok": True, "value": "Mooring 42", "secure": False, "verified": True, "focused": True}
                return {"ok": False, "error": "keyboard focus left target field before Enter"}

        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=1, speak=False, screenshot="never")
        ag = agent.Agent(lcfg, _LegacyHands(), lambda m: None)

        async def _plan_refuse(*a, **kw):
            return {"plan": "Send", "actions": [{"op": "type", "id": 3, "text": "Mooring 42", "replace": True, "enter": True}], "done": True, "say": "Sent"}

        ag.planner.json = _plan_refuse
        res_refuse = await ag.run("Enter and submit")
        self.assertNotEqual(res_refuse, "Sent")
        self.assertEqual(legacy_statuses[-1][0], "error")

        async def _plan_split(*a, **kw):
            return {"plan": "Send", "actions": [{"op": "type", "id": 3, "text": "Mooring 42", "replace": True, "enter": False}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"}

        ag.planner.json = _plan_split
        res_split = await ag.run("Enter and submit")
        self.assertNotEqual(res_split, "Sent")
        self.assertEqual(legacy_statuses[-1][0], "error")
        self.assertEqual(legacy_acts[-1].get("expect_focus_id"), 3)
        self.assertTrue(legacy_acts[-1].get("expect_focused_type"))

        # 4. Untimed terminal final prefers matching active partial end (1300) over historical ended_ms (600).
        finals = []
        st = asr.Stream(config.DEFAULTS, None, lambda t: None, finals.append)
        st.flush_partial_on_last = True
        st.record_seq(19200, 1)  # 0..600ms
        st.mark_event(2)         # PTT at 600ms
        st.record_seq(3200, 0)   # 600..700ms silence
        st.record_seq(19200, 3)  # 700..1300ms fresh prohibition

        async def _blank_term_frames():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press left", "utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "do not send", "end_time": 1300, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press left do not send", "utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}, {"text": "do not send", "definite": True}]}}).encode(), asr._LAST)

        await st._read(_blank_term_frames())
        self.assertEqual(finals, ["press left", "do not send"])
        self.assertEqual(st._last_final_end_ms, 1300)
        self.assertEqual(st.seq_at_ms(st._last_final_start_ms, st._last_final_end_ms), 3)

    async def test_r22_terminal_utterances_inline_retry_refused_refocus_and_twostep_refusal(self) -> None:
        """Utterances-only terminal frames preserve active partial end & slot-rev identity;
        terminal delta with separate segment never falsely marks revision; failed inline Enter,
        refused refocus click, ignored legacy paste, and two-step empty completion after refusal
        all remain fail-closed."""
        from types import SimpleNamespace
        from glide_brain import agent, asr, config, realtime

        # 1. Utterances-only terminal frame preserves active partial end (1300) over historical (600)
        events = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: events.append((t, s1._last_final_end_ms, s1._last_final_is_slot_rev, s1._last_final_slot_key)))
        s1.flush_partial_on_last = True
        s1.record_seq(19200, 1); s1.mark_event(2); s1.record_seq(3200, 0); s1.record_seq(19200, 3)

        async def _utt_only_ptt():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "do not send", "end_time": 1300, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}, {"text": "do not send", "definite": True}]}}).encode(), asr._LAST)

        await s1._read(_utt_only_ptt())
        self.assertEqual(events[-1][0], "do not send")
        self.assertEqual(events[-1][1], 1300)
        self.assertEqual(s1.seq_at_ms(s1._last_final_start_ms, s1._last_final_end_ms), 3)

        # 2. Utterances-only terminal same-interval revision preserves slot-rev identity
        ev2 = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: ev2.append((t, s2._last_final_is_slot_rev, s2._last_final_slot_key)))
        s2.flush_partial_on_last = True

        async def _utt_only_rev():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "the press returned", "start_time": 0, "end_time": 800, "definite": True}]}}).encode(), asr._LAST)

        await s2._read(_utt_only_rev())
        self.assertEqual(ev2[-1], ("the press returned", True, ("st", 0)))

        # 3. Terminal delta with result.text for separate 800-1200ms segment is NOT a revision of 0-800ms
        ev3 = []
        s3 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: ev3.append((t, s3._last_final_is_slot_rev, s3._last_final_slot_key)))
        s3.flush_partial_on_last = True

        async def _delta_top():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 0, "end_time": 800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "the press returned", "utterances": [{"text": "the press returned", "start_time": 800, "end_time": 1200, "definite": True}]}}).encode(), asr._LAST)

        await s3._read(_delta_top())
        self.assertEqual(ev3[-1], ("the press returned", False, ("st", 800)))

        # 4. Executor: failed inline Enter & refused refocus click both keep Return guarded
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        sent = []

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "TextField", "name": "Draft", "x": 100, "y": 200}]}

            async def act(self, op):
                sent.append(dict(op))
                if op["op"] == "type":
                    return {"ok": False, "error": "keyboard focus left target field before Enter", "value": "red\nblue", "secure": False}
                if op["op"] == "click":
                    return {"ok": False, "error": "refused: this is a macOS permission prompt"}
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        rf = realtime.RealtimeFront(cfg, _Hands(), lambda m: None)
        rf.obs = await rf.hands.observe()
        rf.t_task = rf.t_stop = time.perf_counter()
        ok_t, _, _ = await rf._perform({"op": "type", "id": 3, "text": "red\nblue", "replace": True, "enter": True}, True)
        self.assertFalse(ok_t)
        ok_c, _, _ = await rf._perform({"op": "click", "id": 3}, False)
        self.assertFalse(ok_c)
        ok_k, _, _ = await rf._perform({"op": "key", "combo": "return"}, True)
        self.assertFalse(ok_k)
        self.assertEqual([op["op"] for op in sent], ["type", "click"])

        # 5. Legacy Agent: ignored paste blocks split Return, and 2nd empty reply after refusal cannot claim done
        l_acts = []
        l_states = []

        class _LHands:
            def __init__(self, mode):
                self.mode = mode

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Draft", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                l_states.append((state, text))

            async def act(self, op):
                l_acts.append(dict(op))
                if self.mode == "stale":
                    if op["op"] == "type":
                        return {"ok": True, "focused": True, "secure": False, "value": "Old draft"}
                    return {"ok": True}
                return {"ok": False, "error": "refused: this is a macOS permission prompt"}

        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=2, speak=False, screenshot="never")

        # 5a. Ignored legacy paste blocks split Return
        ag1 = agent.Agent(lcfg, _LHands("stale"), lambda m: None)
        turns1 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Mooring 42", "replace": True, "enter": False}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _p1(*a, **kw):
            return next(turns1)
        ag1.planner.json = _p1
        r1 = await ag1.run("Enter Mooring 42 and submit")
        self.assertNotEqual(r1, "Sent")
        self.assertEqual([op["op"] for op in l_acts], ["type"])
        self.assertEqual(l_states[-1][0], "error")

        # 5b. Refusal followed by empty done reply cannot claim done
        l_acts.clear(); l_states.clear()
        ag2 = agent.Agent(lcfg, _LHands("refuse"), lambda m: None)
        turns2 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Mooring 42", "replace": True, "enter": True}], "done": True, "say": "Sent"},
            {"plan": "Claim", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _p2(*a, **kw):
            return next(turns2)
        ag2.planner.json = _p2
        r2 = await ag2.run("Enter Mooring 42 and submit")
        self.assertNotEqual(r2, "Sent")
        self.assertEqual(l_states[-1][0], "error")

    async def test_r23_replay_narrow_post_loss_seq_combined_terminal_unreadable_left_and_empty_type(self) -> None:
        """Replay partial narrows coarse pre_drop_ms, post-loss straddling fresh command maps to
        post-loss seq, combined terminal frames preserve revised slot & post-PTT chronology,
        unreadable paste + navigation key preserve submit guard, and no-op empty type never
        clears unresolved_failure."""
        from glide_brain import agent, asr, config

        # 1. Post-loss fresh utterance straddling old seq=1 (100ms) and new seq=2 (600ms) maps to 2
        s_loss = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        s_loss.record_seq(38400, 1)  # 0..1200ms
        s_loss.record_seq(19200, 2)  # 1200..1800ms
        s_loss._lost_cutoff_seq = 1
        s_loss._lost_cutoff_ms = 700
        self.assertEqual(s_loss.seq_at_ms(1100, 1800), 2)
        self.assertEqual(s_loss.seq_at_ms(0, 700), 1)
        # Coarse un-narrowed lost bound (1200ms, _pre_drop_exact_end=False) still resolves straddling fresh (1100..1800) to post-loss seq 2
        s_loss._pre_drop_exact_end = False
        s_loss._lost_cutoff_ms = 1200
        self.assertEqual(s_loss.seq_at_ms(1100, 1800), 2)
        self.assertEqual(s_loss.seq_at_ms(0, 700), 1)

        # 2. Combined terminal frame (utterances-only, result.text with recased/punctuated text, and
        #    result.text with trailing tail beyond utterances) emits revised historical segment and
        #    new post-PTT prohibition individually with exact metadata
        for mode in ("notop", "top_exact", "top_punct", "top_tail_only"):
            evs = []
            st = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs.append((t, st._last_final_start_ms, st._last_final_end_ms, st._last_final_is_slot_rev, st._last_final_slot_key)))
            st.flush_partial_on_last = True
            st.record_seq(19200, 1); st.mark_event(2); st.record_seq(3200, 0); st.record_seq(19200, 3)

            async def _frames():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "do not send", "start_time": 700, "end_time": 1300, "definite": False}]}}).encode(), 0)
                if mode == "top_tail_only":
                    res = {"text": "Press left. do not send", "utterances": [{"text": "Press left.", "start_time": 0, "end_time": 600, "definite": True}]}
                elif mode == "top_punct":
                    res = {"text": "Press left. Do not send.", "utterances": [{"text": "Press left.", "start_time": 0, "end_time": 600, "definite": True}, {"text": "do not send", "start_time": 700, "end_time": 1300, "definite": True}]}
                else:
                    res = {"utterances": [{"text": "Press left", "start_time": 0, "end_time": 600, "definite": True}, {"text": "do not send", "start_time": 700, "end_time": 1300, "definite": True}]}
                    if mode == "top_exact":
                        res["text"] = "Press left do not send"
                yield asr._frame(asr._RESPONSE, json.dumps({"result": res}).encode(), asr._LAST)

            await st._read(_frames())
            self.assertTrue(evs[-2][3], mode)
            self.assertEqual(evs[-2][4], ("st", 0), mode)
            self.assertEqual(evs[-1][0], "do not send", mode)
            self.assertFalse(evs[-1][3], mode)
            self.assertEqual(st.seq_at_ms(evs[-1][1], evs[-1][2]), 3, mode)

        # 3. Unreadable paste blocks split Return, Left key keeps lost-focus lock, empty type keeps unresolved_failure
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=3, speak=False, screenshot="never")

        class _H:
            def __init__(self, mode):
                self.mode = mode
                self.acts = []
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Draft", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                self.acts.append(dict(op))
                if self.mode == "unreadable":
                    if op["op"] == "type":
                        return {"ok": True, "focused": True, "secure": False, "value": None}
                    return {"ok": True}
                if self.mode == "left_retry":
                    if op["op"] == "type":
                        return {"ok": False, "error": "keyboard focus left target field before Enter"}
                    return {"ok": True}
                if self.mode == "empty_type":
                    if op["op"] == "type" and op.get("enter"):
                        return {"ok": False, "error": "refused: this is a macOS permission prompt"}
                    return {"ok": True}
                return {"ok": True}

        # 3a. Unreadable ignored paste blocks split Return
        h1 = _H("unreadable")
        ag1 = agent.Agent(lcfg, h1, lambda m: None)
        t1 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Pier 27", "replace": True, "enter": False}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _p1(*a, **kw): return next(t1)
        ag1.planner.json = _p1
        self.assertNotEqual(await ag1.run("Enter and submit"), "Sent")
        self.assertEqual([op["op"] for op in h1.acts], ["type"])
        self.assertEqual(h1.states[-1][0], "error")

        # 3b. Left arrow, release, and empty hold after failed inline Enter do NOT unlock bare Return
        h2 = _H("left_retry")
        ag2 = agent.Agent(lcfg, h2, lambda m: None)
        t2 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Pier 27", "replace": True, "enter": True}], "done": True, "say": "Sent"},
            {"plan": "Retry", "actions": [{"op": "key", "combo": "left"}, {"op": "release"}, {"op": "hold", "keys": []}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _p2(*a, **kw): return next(t2)
        ag2.planner.json = _p2
        self.assertNotEqual(await ag2.run("Enter and submit"), "Sent")
        self.assertEqual([(op["op"], op.get("combo")) for op in h2.acts], [("type", None), ("key", "left"), ("release", None), ("hold", None)])
        self.assertEqual(h2.states[-1][0], "error")

        # 3c. Empty no-op type after permission refusal does NOT clear unresolved_failure
        h3 = _H("empty_type")
        ag3 = agent.Agent(lcfg, h3, lambda m: None)
        t3 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Pier 27", "replace": True, "enter": True}], "done": True, "say": "Sent"},
            {"plan": "Noop", "actions": [{"op": "type", "text": ""}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _p3(*a, **kw): return next(t3)
        ag3.planner.json = _p3
        self.assertNotEqual(await ag3.run("Enter and submit"), "Sent")
        self.assertEqual(h3.states[-1][0], "error")

    async def test_r24_second_partial_dual_slot_bare_enter_401_zwsp_and_unverified_retry(self):
        """R24: second partial preserves first unresolved partial; dual-slot & recased/tail-only
        terminal frames preserve revision slots & chronology; bare-enter type & U+200B & string
        booleans & unverified retries all fail closed."""
        from glide_brain import agent, asr, config, text_utils

        # 1. Exact ASCII space/tab parity for submit combos (rejects U+200B & empty middle segment)
        self.assertTrue(text_utils.is_submit_combo("Return"))
        self.assertTrue(text_utils.is_submit_combo("cmd+ \tEnter"))
        for bad in ("\u200bReturn", "cmd+\u200bEnter", "cmd+ +Return", "\u00a0Return", "\nReturn"):
            self.assertFalse(text_utils.is_submit_combo(bad), bad)

        # 2. #13: recased prefix suffix, tail-only frame_top, and dual-slot nonverbal revisions
        for label, pre_utts, last_res, want in (
            (
                "recased_suffix",
                [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}],
                {"text": "Press Left. do not send", "utterances": [{"text": "Press left.", "start_time": 0, "end_time": 600, "definite": True}]},
                [("Press left.", True, ("st", 0)), ("do not send", False, None)],
            ),
            (
                "tail_only_top",
                [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}],
                {"text": "do not send", "utterances": [{"text": "Press left.", "start_time": 0, "end_time": 600, "definite": True}, {"text": "do not send", "start_time": 700, "end_time": 1300, "definite": True}]},
                [("Press left.", True, ("st", 0)), ("do not send", False, ("st", 700))],
            ),
            (
                "dual_slot_nonverbal",
                [
                    {"text": "press return", "start_time": 0, "end_time": 800, "definite": True},
                    {"text": "rainy afternoon", "start_time": 800, "end_time": 1200, "definite": True},
                ],
                {"text": "... ...", "utterances": [{"text": "...", "start_time": 0, "end_time": 800, "definite": True}, {"text": "...", "start_time": 800, "end_time": 1200, "definite": True}]},
                [("...", True, ("st", 0)), ("...", True, ("st", 800))],
            ),
        ):
            evs = []
            st = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs.append((t, st._last_final_is_slot_rev, st._last_final_slot_key)))
            st.flush_partial_on_last = True

            async def _f(p=pre_utts, lr=last_res):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": p}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": lr}).encode(), asr._LAST)

            await st._read(_f())
            self.assertEqual(evs[-len(want):], want, label)

        # 3. #8/#14: bare-enter type retry, string enter:"false", and unverified paste retry all fail closed
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=3, speak=False, screenshot="never")

        class _Hands:
            def __init__(self, mode):
                self.mode = mode
                self.acts = []
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Identifier", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                self.acts.append(dict(op))
                if self.mode == "bare_enter_retry":
                    if len(self.acts) == 1:
                        return {"ok": False, "error": "keyboard focus left target field before Enter"}
                    return {"ok": True}
                if self.mode == "str_false":
                    if len(self.acts) == 1:
                        return {"ok": False, "error": "refused: macOS permission prompt"}
                    return {"ok": True}
                if self.mode == "unverified_retry":
                    if len(self.acts) == 1:
                        return {"ok": False, "error": "refused: macOS permission prompt"}
                    return {"ok": True, "focused": True, "secure": False, "value": None}
                return {"ok": True}

        # 3a. Bare type(text="", enter=True) blocked after failed inline Enter
        h1 = _Hands("bare_enter_retry")
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": True}], "done": False, "say": ""},
            {"plan": "Retry", "actions": [{"op": "type", "text": "", "enter": True}], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _j1(*a, **kw): return next(p1)
        a1.planner.json = _j1
        self.assertNotEqual(await a1.run("Submit"), "Sent")
        self.assertEqual(len(h1.acts), 1)
        self.assertEqual(h1.states[-1][0], "error")

        # 3b. String enter:"false" normalized to False -> no-op type cannot clear refusal
        h2 = _Hands("str_false")
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": True}], "done": False, "say": ""},
            {"plan": "Noop", "actions": [{"op": "type", "text": "", "replace": False, "enter": "false"}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _j2(*a, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Submit"), "Sent")
        self.assertIs(h2.acts[1]["enter"], False)
        self.assertEqual(h2.states[-1][0], "error")

        # 3c. Unverified unreadable paste retry cannot clear prior refusal
        h3 = _Hands("unverified_retry")
        a3 = agent.Agent(lcfg, h3, lambda m: None)
        p3 = iter([
            {"plan": "Update", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Retry", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j3(*a, **kw): return next(p3)
        a3.planner.json = _j3
        self.assertNotEqual(await a3.run("Update draft"), "Updated")
        self.assertEqual(h3.states[-1][0], "error")

    async def test_r25_shared_prefix_quiet_first_extension_click_unverified_and_bool_order(self):
        """R25: shorter/later partial never advances first partial end; quiet first partial
        is never overwritten by later partial; same-slot extension & unchanged-utt top text
        preserve revision/chronology; click never clears unverified paste or refused type;
        click double='false' stays single click; hold.keys list is preserved; ++ combos rejected."""
        from glide_brain import agent, asr, config, text_utils

        # 1. Repeated / leading / trailing '+' separators rejected cleanly
        for bad in ("cmd++Return", "+Return", "Return+", "++"):
            self.assertFalse(text_utils.is_submit_combo(bad), bad)

        # 2. #12: shorter/later partial ('do' at 1900..2200) and quiet first partial ('do not send' w/ seq=None)
        li = asr.Listener(config.DEFAULTS, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None)
        s = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        li.stream = s
        s.record_seq(2200 * 32, 1)
        s._partial_start_ms, s._partial_end_ms = 800, 1500
        li._partial("do not send")
        s._partial_start_ms, s._partial_end_ms = 1900, 2200
        li._partial("do")
        self.assertEqual(s._first_verbal_partial, "do not send")
        self.assertEqual(s._first_verbal_end_ms, 1500)

        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: None)
        li.stream = s2
        s2._partial_start_ms, s2._partial_end_ms = 800, 0
        li._partial("do not send")
        s2.record_seq(2000 * 32, 1)
        s2._partial_start_ms, s2._partial_end_ms = 1900, 2000
        li._partial("nice")
        self.assertEqual(s2._first_verbal_partial, "do not send")
        self.assertEqual(s2._first_verbal_end_ms, 0)

        # 3. #13: same-slot extension retains is_slot_rev=True & slot=('st',0); unchanged-utt top tail drops old start
        evs1 = []
        st1 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs1.append((t, st1._last_final_is_slot_rev, st1._last_final_slot_key)))
        st1.flush_partial_on_last = True
        async def _f1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 1800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": '"Press Return" was the title.', "utterances": [{"text": '"Press Return" was the title.', "start_time": 0, "end_time": 1800, "definite": True}]}}).encode(), asr._LAST)
        await st1._read(_f1())
        self.assertEqual(evs1[-1], ('"Press Return" was the title.', True, ("st", 0)))

        evs2 = []
        st2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs2.append((t, st2._last_final_start_ms, st2._last_final_end_ms)))
        st2.flush_partial_on_last = True
        st2.record_seq(19200, 1); st2.mark_event(2); st2.record_seq(3200, 0); st2.record_seq(19200, 3)
        async def _f2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "do not send", "start_time": 700, "end_time": 1300, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "do not send", "utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), asr._LAST)
        await st2._read(_f2())
        self.assertEqual(evs2[-1], ("do not send", 700, 1300))
        self.assertEqual(st2.seq_at_ms(evs2[-1][1], evs2[-1][2]), 3)

        # 4. #8/#14: click never clears unverified paste or refused type; click double="false" stays single click; hold.keys kept as list
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=4, speak=False, screenshot="never")

        class _H:
            def __init__(self, mode):
                self.mode = mode
                self.acts = []
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Identifier", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                self.acts.append(dict(op))
                if self.mode == "submit_click" and op["op"] == "type" and op.get("text"):
                    return {"ok": True, "focused": True, "secure": False, "value": None}
                if self.mode == "refocus" and op["op"] == "type":
                    if len([x for x in self.acts if x["op"] == "type"]) == 1:
                        return {"ok": False, "error": "refused: macOS permission prompt"}
                    return {"ok": True, "focused": True, "secure": False, "value": None}
                return {"ok": True}

        h1 = _H("submit_click")
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Type", "actions": [{"op": "type", "id": 3, "text": "Gate B4", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Click+Enter", "actions": [{"op": "click", "id": 3}, {"op": "type", "text": "", "enter": True}], "done": True, "say": "Sent"},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _j1(*a, **kw): return next(p1)
        a1.planner.json = _j1
        self.assertNotEqual(await a1.run("Enter and submit"), "Sent")
        self.assertEqual([x["op"] for x in h1.acts], ["type", "click"])
        self.assertEqual(h1.states[-1][0], "error")

        h2 = _H("refocus")
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Edit", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Refocus", "actions": [{"op": "click", "id": 3}], "done": False, "say": ""},
            {"plan": "Retry", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j2(*a, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Update draft"), "Updated")
        self.assertEqual(h2.states[-1][0], "error")

        h3 = _H("bools")
        a3 = agent.Agent(lcfg, h3, lambda m: None)
        p3 = iter([
            {"plan": "Click+Hold", "actions": [{"op": "click", "id": 3, "double": "false"}, {"op": "hold", "keys": ["left"]}], "done": True, "say": "Done"},
        ])
        async def _j3(*a, **kw): return next(p3)
        a3.planner.json = _j3
        await a3.run("Click once and hold left")
        self.assertEqual(h3.acts[0]["op"], "click")
        self.assertIs(h3.acts[0]["double"], False)
        self.assertEqual(h3.acts[1]["keys"], ["left"])

    async def test_r26_endonly_batched_partials_repeat_slot_post_click_rollback_and_consecutive_refusal(self):
        """R26: end-only partial never widens first partial end; batched nondefinite partials preserve
        earliest verbal partial; untimed partial + unchanged utts drops historical ended_ms; distinct
        timed repeat slot emits callback; refocus click preserves expect_focus_value; consecutive
        refusals never erase unresolved_type_failure."""
        from glide_brain import agent, asr, config

        # 1. #12: end-only 'stop signs' (end=2200) after timed 'stop' (800..1500), plus batched partials
        li = asr.Listener(config.DEFAULTS, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None)
        s = asr.Stream(config.DEFAULTS, None, li._partial, lambda t: None)
        li.stream = s
        s.record_seq(2200 * 32, 1)
        async def _f_endonly():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "stop", "start_time": 800, "end_time": 1500, "definite": False},
                {"text": "stop signs", "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
        await s._read(_f_endonly())
        self.assertEqual(s._first_verbal_partial, "stop")
        self.assertEqual(s._first_verbal_end_ms, 1500)

        s_batch = asr.Stream(config.DEFAULTS, None, li._partial, lambda t: None)
        li.stream = s_batch
        s_batch.record_seq(2200 * 32, 1)
        async def _f_batch():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "do not send", "start_time": 800, "end_time": 1500, "definite": False},
                {"text": "nice", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
        await s_batch._read(_f_batch())
        self.assertEqual(s_batch._first_verbal_partial, "do not send")
        self.assertEqual(s_batch._first_verbal_end_ms, 1500)

        # 2. #13: untimed partial + unchanged utts must not inherit ended_ms=600; distinct timed repeat emits
        evs1 = []
        st1 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs1.append((t, st1._last_final_start_ms, st1._last_final_end_ms)))
        st1.flush_partial_on_last = True
        st1.record_seq(19200, 1); st1.mark_event(2); st1.record_seq(3200, 0); st1.record_seq(19200, 3)
        async def _f_untimed():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "do not send", "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "do not send", "utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), asr._LAST)
        await st1._read(_f_untimed())
        self.assertEqual(evs1[-1], ("do not send", None, None))
        self.assertEqual(st1.seq_at_ms(evs1[-1][1], evs1[-1][2]), 3)

        evs2 = []
        st2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs2.append((t, st2._last_final_start_ms, st2._last_final_end_ms, st2._last_final_slot_key)))
        st2.flush_partial_on_last = True
        async def _f_rep():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press left", "utterances": [{"text": "press left", "start_time": 700, "end_time": 1300, "definite": True}]}}).encode(), asr._LAST)
        await st2._read(_f_rep())
        self.assertEqual(len(evs2), 2)
        self.assertEqual(evs2[-1], ("press left", 700, 1300, ("st", 700)))

        # 3. #8/#14: refocus click keeps expect_focus_value; consecutive refusals keep unresolved_type_failure
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=5, speak=False, screenshot="never")

        class _H:
            def __init__(self, mode):
                self.mode = mode
                self.acts = []
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Identifier", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                self.acts.append(dict(op))
                if self.mode == "post_click_val":
                    if op["op"] == "type":
                        return {"ok": False, "error": "keyboard focus left target field before Enter", "value": "Bay 27", "secure": False}
                    return {"ok": True}
                if self.mode == "double_refuse":
                    if len(self.acts) <= 2:
                        return {"ok": False, "error": "refused: macOS permission prompt"}
                    return {"ok": True}
                return {"ok": True}

        h1 = _H("post_click_val")
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": True}], "done": False, "say": ""},
            {"plan": "Refocus+Enter", "actions": [{"op": "click", "x": 100, "y": 200}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"},
        ])
        async def _j1(*a, **kw): return next(p1)
        a1.planner.json = _j1
        await a1.run("Enter and submit")
        self.assertEqual(h1.acts[-1].get("expect_focus_value"), "Bay 27")

        h2 = _H("double_refuse")
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Edit", "actions": [{"op": "type", "id": 3, "text": "Bay 27", "replace": True, "enter": False}], "done": False, "say": ""},
            {"plan": "Click1", "actions": [{"op": "click", "id": 3}], "done": False, "say": ""},
            {"plan": "Click2", "actions": [{"op": "click", "id": 3}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j2(*a, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Update draft"), "Updated")
        self.assertEqual(h2.states[-1][0], "error")

    async def test_r27_terminal_live_batch_reverse_order_multi_result_punct_dup_and_submit_refusal(self):
        """R27: terminal nondefinite batch preserves prohibition; untimed-then-timed & reverse-order
        batches lock earliest partial; multi-result stale top falls back to new definite; punctuation-only
        trailing slot never re-emits command; refocus click rebinds ID; refused submit stays sticky."""
        from glide_brain import agent, asr, config

        # 1. #12: terminal frame without result.text carrying 2 nondefinite items preserves both
        evs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs.append)
        s1.flush_partial_on_last = True
        async def _f_tbatch():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "do not send", "start_time": 800, "end_time": 1500, "definite": False},
                {"text": "nice weather today", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), asr._LAST)
        await s1._read(_f_tbatch())
        self.assertEqual(evs, ["do not send nice weather today"])

        # 2. #12: untimed-then-timed batch + reverse-order batch both lock earliest timed partial
        li = asr.Listener(config.DEFAULTS, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None)
        s2 = asr.Stream(config.DEFAULTS, None, li._partial, lambda t: None)
        li.stream = s2
        s2.record_seq(2200 * 32, 1)
        async def _f_ut():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "stop"}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "stop", "start_time": 800, "end_time": 1500, "definite": False},
                {"text": "stop signs", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
        await s2._read(_f_ut())
        self.assertEqual(s2._first_verbal_partial, "stop")
        self.assertEqual(s2._first_verbal_end_ms, 1500)

        s3 = asr.Stream(config.DEFAULTS, None, li._partial, lambda t: None)
        li.stream = s3
        s3.record_seq(2200 * 32, 1)
        async def _f_rev():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "nice", "start_time": 1900, "end_time": 2200, "definite": False},
                {"text": "do not send", "start_time": 800, "end_time": 1500, "definite": False},
            ]}}).encode(), 0)
        await s3._read(_f_rev())
        self.assertEqual(s3._first_verbal_partial, "do not send")
        self.assertEqual(s3._first_verbal_end_ms, 1500)

        # 3. #13: multi-result stale top + new definite emits new definite; trailing punct never duplicates
        evs_m = []
        sm = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs_m.append((t, sm._last_final_start_ms, sm._last_final_end_ms)))
        sm.flush_partial_on_last = True
        async def _f_multi():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": [
                {"text": "press return", "utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]},
                {"utterances": [{"text": "do not send", "start_time": 700, "end_time": 1300, "definite": True}]},
            ]}).encode(), asr._LAST)
        await sm._read(_f_multi())
        self.assertEqual(evs_m[-1], ("do not send", 700, 1300))

        evs_d = []
        sd = asr.Stream(config.DEFAULTS, None, lambda t: None, evs_d.append)
        sd.flush_partial_on_last = True
        async def _f_dup():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "Press return.", "utterances": [
                {"text": "press return", "start_time": 0, "end_time": 600, "definite": True},
                {"text": ".", "start_time": 600, "end_time": 1200, "definite": True},
            ]}}).encode(), asr._LAST)
        await sd._read(_f_dup())
        self.assertEqual(evs_d, ["press return"])

        # 4. #8/#14: refocus click rebinds ID on unscoped type; refused key(return) survives click
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=4, speak=False, screenshot="never")

        class _H:
            def __init__(self, mode):
                self.mode = mode
                self.acts = []
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Alice", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                self.acts.append(dict(op))
                if op["op"] == "type":
                    return {"ok": True, "focused": True, "secure": False, "value": "Gate B4", "verified": True}
                if self.mode == "key_refuse" and op["op"] == "key":
                    return {"ok": False, "error": "refused: macOS permission prompt"}
                return {"ok": True}

        h1 = _H("rebind")
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Type+Click+Send", "actions": [{"op": "type", "text": "Gate B4", "replace": True, "enter": False}, {"op": "click", "id": 3}, {"op": "key", "combo": "return"}], "done": True, "say": "Sent"},
        ])
        async def _j1(*a, **kw): return next(p1)
        a1.planner.json = _j1
        await a1.run("Enter and submit")
        self.assertEqual(h1.acts[-1].get("expect_focus_id"), 3)

        h2 = _H("key_refuse")
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Submit", "actions": [{"op": "type", "id": 3, "text": "Gate B4", "replace": True, "enter": False}, {"op": "key", "combo": "return"}], "done": False, "say": ""},
            {"plan": "Click", "actions": [{"op": "click", "id": 3}], "done": False, "say": ""},
            {"plan": "Done", "actions": [], "done": True, "say": "Sent"},
        ])
        async def _j2(*a, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Enter and submit"), "Sent")
        self.assertEqual(h2.states[-1][0], "error")

    async def test_r28_prelude_batch_subset_top_cosmetic_echo_and_unverified_initial_claim(self):
        """R28: earlier partial in batch after unchanged tail locks earliest bound; multi-result
        superset stale top yields new subset command; repeat partial on finalized slot & punct-only
        slot revision never duplicate; unverified initial draft paste blocks false completion."""
        from glide_brain import agent, asr, config

        # 1. #12: 'nice' (1900..2200) followed by batch [('do not send', 800..1500), ('nice', 1900..2200)]
        li = asr.Listener(config.DEFAULTS, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None)
        s = asr.Stream(config.DEFAULTS, None, li._partial, lambda t: None)
        li.stream = s
        s.record_seq(2200 * 32, 1)
        async def _f_pre():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "nice", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "do not send", "start_time": 800, "end_time": 1500, "definite": False},
                {"text": "nice", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
        await s._read(_f_pre())
        self.assertEqual(s._first_verbal_partial, "do not send")
        self.assertEqual(s._first_verbal_end_ms, 1500)

        # 2. #13: multi-result superset stale top ('press right then press return') + new subset 'press right'
        evs = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, lambda t: evs.append((t, s2._last_final_start_ms, s2._last_final_end_ms)))
        s2.flush_partial_on_last = True
        async def _f_sub():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "press right then press return", "start_time": 0, "end_time": 600, "definite": True},
            ]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": [
                {"text": "press right then press return", "utterances": [{"text": "press right then press return", "start_time": 0, "end_time": 600, "definite": True}]},
                {"utterances": [{"text": "press right", "start_time": 700, "end_time": 1300, "definite": True}]},
            ]}).encode(), asr._LAST)
        await s2._read(_f_sub())
        self.assertEqual(evs[-1], ("press right", 700, 1300))

        # 3. #13: repeat partial on finalized slot & nonverbal punct->punct revision never duplicate
        evs3 = []
        s3 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs3.append)
        s3.flush_partial_on_last = True
        async def _f_echo():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), asr._LAST)
        await s3._read(_f_echo())
        self.assertEqual(evs3, ["press return"])

        evs4 = []
        s4 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs4.append)
        s4.flush_partial_on_last = True
        async def _f_revp():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": ".", "start_time": 600, "end_time": 1200, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [
                {"text": "press return", "start_time": 0, "end_time": 600, "definite": True},
                {"text": "!", "start_time": 600, "end_time": 1200, "definite": True},
            ]}}).encode(), asr._LAST)
        await s4._read(_f_revp())
        self.assertEqual(evs4, ["press return", "."])

        # 4. #14: initial ignored unreadable paste blocks false 'Updated' even without prior refusal
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=3, speak=False, screenshot="never")

        class _H:
            def __init__(self):
                self.states = []

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Identifier", "x": 100, "y": 200}]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                if op["op"] == "type":
                    return {"ok": True, "focused": True, "secure": False, "value": None}
                return {"ok": True}

        h = _H()
        a = agent.Agent(lcfg, h, lambda m: None)
        p = iter([
            {"plan": "Update", "actions": [{"op": "type", "id": 3, "text": "Gate B4", "replace": True, "enter": False}], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j(*a0, **kw): return next(p)
        a.planner.json = _j
        self.assertNotEqual(await a.run("Update draft"), "Updated")
        self.assertEqual(h.states[-1][0], "error")

    async def test_r29_untimed_batch_preempt_echo_history_and_per_target_claims(self):
        """R29 invariants: untimed batch isolation, end-only/untimed prelude preemption, stale partial echo & multi-history top suppression, per-target & no-op claim guards."""
        from types import SimpleNamespace
        from glide_brain import agent, asr, config, realtime

        # 1. #12a: untimed 'stop' alongside timed 'stop signs' keeps 'stop' as first unresolved partial
        l1 = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
        s1 = asr.Stream(config.DEFAULTS, None, l1._partial, l1._final)
        l1.stream = s1
        s1.record_seq(2300 * 32, 1)
        async def _f_untimed():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 800, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "definite": False}, {"text": "stop signs", "start_time": 1900, "end_time": 2200, "definite": False}]}}).encode(), 0)
        await s1._read(_f_untimed())
        self.assertEqual(s1._first_verbal_partial, "stop")

        # 2. #12b: end-only earlier item (end=1500 <= start=1900) & untimed prelude both preempt to earlier prohibition
        for prelude in ({"text": "lovely", "start_time": 1900, "end_time": 2200, "definite": False}, {"text": "lovely", "definite": False}):
            l2 = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
            s2 = asr.Stream(config.DEFAULTS, None, l2._partial, l2._final)
            l2.stream = s2
            s2.record_seq(2300 * 32, 1)
            async def _f_pre(pre=prelude):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [pre]}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                    {"text": "cancel that order", "end_time": 1500, "definite": False},
                    {"text": "lovely", "start_time": 1900, "end_time": 2200, "definite": False},
                ]}}).encode(), 0)
            await s2._read(_f_pre())
            self.assertEqual(s2._first_verbal_partial, "cancel that order")
            self.assertEqual(s2._first_verbal_end_ms, 1500)

        # 3. #13a: truncated partial stem on finalized slot never causes duplicate Return on unchanged terminal frame
        evs3 = []
        s3 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs3.append)
        s3.flush_partial_on_last = True
        async def _f_stem():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press ret", "utterances": [{"text": "press ret", "start_time": 0, "end_time": 600, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), asr._LAST)
        await s3._read(_f_stem())
        self.assertEqual(evs3, ["press return"])

        # 4. #13b: multi-slot history stale aggregate top & punct revision + fresh subset emit only fresh command
        evs4 = []
        s4 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs4.append)
        s4.flush_partial_on_last = True
        async def _f_hist():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press right then press return", "start_time": 400, "end_time": 1600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": [
                {"text": "press right then press return", "utterances": [{"text": "press right then press return", "start_time": 400, "end_time": 1600, "definite": True}]},
                {"text": "press right then press return", "utterances": [{"text": "press right", "start_time": 1700, "end_time": 2300, "definite": True}]},
            ]}).encode(), asr._LAST)
        await s4._read(_f_hist())
        self.assertEqual(evs4, ["nice weather", "press right then press return", "press right"])

        evs5 = []
        s5 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs5.append)
        s5.flush_partial_on_last = True
        async def _f_punct():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press right then press return", "start_time": 0, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": ".", "start_time": 600, "end_time": 600, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press right then press return", "utterances": [
                {"text": "press right then press return", "start_time": 0, "end_time": 600, "definite": True},
                {"text": "!", "start_time": 600, "end_time": 600, "definite": True},
                {"text": "press right", "start_time": 700, "end_time": 1300, "definite": True},
            ]}}).encode(), asr._LAST)
        await s5._read(_f_punct())
        self.assertEqual([x for x in evs5 if any(c.isalnum() for c in x)], ["press right then press return", "press right"])

        # 5. #14: verified edit on field 4 never clears unresolved failure on field 3; empty type never clears WS/driver unmet
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=2, speak=False, screenshot="never")

        class _H2:
            def __init__(self):
                self.states = []
                self.fields = {3: "Old draft", 4: "Old memo"}

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [
                    {"id": 3, "role": "AXTextField", "name": "Identifier", "x": 3, "y": 0},
                    {"id": 4, "role": "AXTextField", "name": "Memo", "x": 4, "y": 0},
                ]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                if op["op"] == "type" and op.get("id") == 3:
                    return {"ok": True, "focused": True, "secure": False, "value": None}
                if op["op"] == "type" and op.get("id") == 4:
                    self.fields[4] = op["text"]
                    return {"ok": True, "focused": True, "secure": False, "value": op["text"], "verified": True}
                return {"ok": True}

        h2 = _H2()
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Edit", "actions": [{"op": "type", "id": 3, "text": "Lake-87", "replace": True, "enter": False}, {"op": "type", "id": 4, "text": "Blue", "replace": True, "enter": False}], "done": True, "say": "Both fields updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both fields updated"},
        ])
        async def _j2(*a0, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Update both"), "Both fields updated")
        self.assertEqual(h2.states[-1][0], "error")

        # No-op type must not clear realtime.unmet
        rcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        rcfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)
        rf = realtime.RealtimeFront(rcfg, h2, lambda m: None)
        rf.unmet["refused:type:('init', 0)"] = "Type 'Lake-87'"
        rf._perform = lambda op, irrev=False: asyncio.sleep(0, result=(True, "Typed", False))
        rf._output = lambda *a, **kw: None
        rf.obs = {"app": "Editor", "pid": 111, "elements": []}
        rf.request = "Update Identifier"
        rf.turn = 1
        rf.ws = SimpleNamespace(_is_noop=True)
        await rf._execute([{"call_id": "1", "name": "type_text", "arguments": json.dumps({"text": "", "replace": False, "enter": False})}], "")
        self.assertIn("refused:type:('init', 0)", rf.unmet)

    async def test_r30_shared_prefix_prelude_suffix_echo_and_field_token_claims(self):
        """R30 invariants: shared-prefix untimed prelude preemption, completed suffix duplicate suppression, and field_token + exact payload claim recovery."""
        from types import SimpleNamespace
        from glide_brain import agent, asr, config, realtime

        # 1. #12: shared-prefix untimed prelude ('stop signs') + disjoint earlier peer ('stop' 800..1500)
        for batch in (
            [{"text": "stop", "start_time": 800, "end_time": 1500, "definite": False}, {"text": "stop signs", "start_time": 1900, "end_time": 2200, "definite": False}],
            [{"text": "stop signs", "start_time": 1900, "end_time": 2200, "definite": False}, {"text": "stop", "start_time": 800, "end_time": 1500, "definite": False}],
        ):
            li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
            st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
            li.stream = st
            st.record_seq(2300 * 32, 1)
            async def _f_pre(b=batch):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "buy 100", "start_time": 10, "end_time": 800, "definite": True}]}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "stop signs"}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": b}}).encode(), 0)
            await st._read(_f_pre())
            self.assertEqual(st._first_verbal_partial, "stop")
            self.assertEqual(st._first_verbal_end_ms, 1500)

        # 2. #13: multi-slot history + unchanged terminal suffix does not re-emit command
        evs = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda t: None, evs.append)
        s2.flush_partial_on_last = True
        async def _f_suf():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), asr._LAST)
        await s2._read(_f_suf())
        self.assertEqual(evs, ["nice weather", "press return"])

        # 3. #14: field_token distinguishes distinct fields even with identical payload; wrong text/mode on same field stays unresolved
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=2, speak=False, screenshot="never")

        class _HTok:
            def __init__(self, ops_out):
                self.states = []
                self.ops_out = iter(ops_out)

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [
                    {"id": 3, "role": "AXTextField", "name": "Identifier", "x": 3, "y": 0},
                    {"id": 4, "role": "AXTextField", "name": "Memo", "x": 4, "y": 0},
                ]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                return next(self.ops_out)

        # Same payload "Cedar-93" on token 2 must not clear failed edit on token 1
        h1 = _HTok([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Cedar-93", "verified": True, "field_token": 2},
        ])
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Edit", "actions": [{"op": "type", "text": "Cedar-93", "replace": True, "enter": False}, {"op": "type", "id": 4, "text": "Cedar-93", "replace": True, "enter": False}], "done": True, "say": "Both fields updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both fields updated"},
        ])
        async def _j1(*a0, **kw): return next(p1)
        a1.planner.json = _j1
        self.assertNotEqual(await a1.run("Set both to Cedar-93"), "Both fields updated")
        self.assertEqual(h1.states[-1][0], "error")

        # Wrong text on same token 1 must not clear failed replace "Cedar-93"
        h2 = _HTok([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Cedar", "verified": True, "field_token": 1},
        ])
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Edit", "actions": [{"op": "type", "id": 3, "text": "Cedar-93", "replace": True, "enter": False}, {"op": "type", "id": 3, "text": "Cedar", "replace": True, "enter": False}], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j2(*a0, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Set Identifier to Cedar-93"), "Updated")
        self.assertEqual(h2.states[-1][0], "error")

    async def test_r31_quiet_gap_thinned_echo_and_multi_obligation_claims(self):
        """R31 invariants: quiet-gap earlier capture & touching-endpoint preemption, thinned-endpoint & top-suffix echo suppression, multi-edit obligations & no tokenless wildcard."""
        from glide_brain import agent, asr, config

        # 1. #12: quiet gap split spans + touching-endpoint shared-prefix peer both keep earliest unresolved partial
        for mode in ("split", "touch"):
            li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
            st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
            li.stream = st
            st.record_seq(32 * 840, 1)
            if mode == "split":
                st.record_seq(32 * 300, 0)
                st.record_seq(32 * 520, 2)
                earlier = {"text": "cancel", "start_time": 120, "end_time": 840, "definite": False}
                later = {"text": "cancel culture", "start_time": 1140, "end_time": 1660, "definite": False}
            else:
                st.record_seq(32 * 820, 1)
                earlier = {"text": "cancel", "end_time": 840, "definite": False}
                later = {"text": "cancel culture", "start_time": 840, "end_time": 1660, "definite": False}
            async def _f(e=earlier, l=later):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "cancel culture"}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [l, e]}}).encode(), 0)
            await st._read(_f())
            self.assertEqual(st._first_verbal_partial, "cancel")
            self.assertEqual(st._first_verbal_seq, 1)
            self.assertEqual(st._first_verbal_end_ms, 840)

        # 2. #13: thinned-endpoint definite echoes (end-only, start-only) & top-only historical suffix never duplicate
        for mode in ("end", "start", "top_none", "top_top"):
            evs = []
            st = asr.Stream(config.DEFAULTS, None, lambda _: None, evs.append)
            st.flush_partial_on_last = True
            st.record_seq(32 * 830, 1)
            st.record_seq(32 * 950, 2)
            st.record_seq(32 * 660, 0)
            pre = {"text": "lunch is ready", "start_time": 0, "end_time": 830, "definite": True}
            old = {"text": "press tab", "start_time": 830, "end_time": 1780, "definite": True}
            frames = [{"utterances": [pre]}, {"utterances": [old]}]
            term = {"text": "press tab", "utterances": [dict(old)]}
            if mode == "end":
                term["utterances"][0].pop("start_time")
            elif mode == "start":
                term["utterances"][0].pop("end_time")
            elif mode == "top_none":
                frames.append({"text": "press tab"})
                term.pop("text")
            else:
                frames.append({"text": "press tab"})
                term.pop("utterances")
            frames.append(term)
            async def _fe(fs=frames):
                for idx, pkt in enumerate(fs):
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST if idx + 1 == len(fs) else 0)
            await st._read(_fe())
            self.assertEqual(evs, ["lunch is ready", "press tab"], mode)

        # 3. #14: two failed edits on same field keep both obligations; tokenless cross-field switch never clears initial failure
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=3, speak=False, screenshot="never")

        class _HMulti:
            def __init__(self, outs):
                self.states = []
                self.outs = iter(outs)

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [
                    {"id": 3, "role": "AXTextField", "name": "Identifier", "x": 3, "y": 0},
                    {"id": 4, "role": "AXTextField", "name": "Memo", "x": 4, "y": 0},
                ]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                return next(self.outs)

        # Both replace and append fail on token 1; retrying only append must NOT allow done
        hm = _HMulti([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Old draft [review]", "verified": True, "field_token": 1},
        ])
        am = agent.Agent(lcfg, hm, lambda m: None)
        pm = iter([
            {"plan": "Edit", "actions": [{"op": "type", "id": 3, "text": "Report-17", "replace": True, "enter": False}, {"op": "type", "text": " [review]", "replace": False, "enter": False}], "done": False},
            {"plan": "Retry append", "actions": [{"op": "type", "text": " [review]", "replace": False, "enter": False}], "done": True, "say": "Done"},
            {"plan": "Done", "actions": [], "done": True, "say": "Done"},
        ])
        async def _jm(*a0, **kw): return next(pm)
        am.planner.json = _jm
        self.assertNotEqual(await am.run("Replace then append"), "Done")
        self.assertEqual(hm.states[-1][0], "error")

        # Tokenless initial fail + explicit click to Memo + matching payload must NOT clear Identifier failure
        hf = _HMulti([
            {"ok": True, "focused": True, "secure": False, "value": None},
            {"ok": True},
            {"ok": True, "focused": True, "secure": False, "value": "Juniper-81", "verified": True},
        ])
        af = agent.Agent(lcfg, hf, lambda m: None)
        pf = iter([
            {"plan": "Edit", "actions": [{"op": "type", "text": "Juniper-81", "replace": True, "enter": False}, {"op": "click", "id": 4}, {"op": "type", "text": "Juniper-81", "replace": True, "enter": False}], "done": True, "say": "Both updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both updated"},
        ])
        async def _jf(*a0, **kw): return next(pf)
        af.planner.json = _jf
        self.assertNotEqual(await af.run("Set both to Juniper-81"), "Both updated")
        self.assertEqual(hf.states[-1][0], "error")

    async def test_r32_split_packet_min_restoration_silence_advance_and_destructive_replace(self):
        """R32 invariants: split-packet earliest partial preemption, non-degrading timing restoration & truncated top echo suppression, focus-loss slot advance, and destructive replacement re-adding erased appends."""
        from glide_brain import agent, asr, config

        # 1. #12: split packets (quiet-gap and touching end-only, forward and reverse) preserve earliest partial
        for mode in ("quiet", "touch"):
            for direction in ("forward", "reverse"):
                li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
                st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
                li.stream = st
                st.record_seq(32 * 650, 1)
                if mode == "quiet":
                    st.record_seq(32 * 500, 0)
                    st.record_seq(32 * 515, 2)
                    earlier = {"text": "hold on", "start_time": 120, "end_time": 650, "definite": False}
                    later = {"text": "hold on tight", "start_time": 1150, "end_time": 1665, "definite": False}
                else:
                    st.record_seq(32 * 1015, 1)
                    earlier = {"text": "hold on", "end_time": 650, "definite": False}
                    later = {"text": "hold on tight", "start_time": 650, "end_time": 1665, "definite": False}
                seq = [earlier, later] if direction == "forward" else [later, earlier]
                pkts = [{"text": "hold on tight"}, {"utterances": [seq[0]]}, {"utterances": [seq[1]]}]
                async def _f_sp(ps=pkts):
                    for p in ps:
                        yield asr._frame(asr._RESPONSE, json.dumps({"result": p}).encode(), 0)
                await st._read(_f_sp())
                self.assertEqual(st._first_verbal_partial, "hold on", (mode, direction))
                self.assertEqual(st._first_verbal_seq, 1, (mode, direction))
                self.assertEqual(st._first_verbal_end_ms, 650, (mode, direction))

        # 2. #13: thinned punct revision -> restored interval, untimed silence echo, and truncated top echo never duplicate
        for mode in ("end_restore", "start_restore", "neither_bare", "top_truncated"):
            evs = []
            st = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append((t, st._last_final_is_slot_rev)))
            st.flush_partial_on_last = True
            st.record_seq(32 * 400, 1)
            st.record_seq(32 * 600, 2)
            st.record_seq(32 * 600, 0)
            pre = {"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}
            old = {"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}
            frames = [{"utterances": [pre]}, {"utterances": [old]}]
            if mode == "end_restore":
                frames.append({"text": "Press return.", "utterances": [{"text": "Press return.", "end_time": 1000, "definite": True}]})
                frames.append({"text": "press return", "utterances": [old]})
            elif mode == "start_restore":
                frames.append({"text": "Press return.", "utterances": [{"text": "Press return.", "start_time": 400, "definite": True}]})
                frames.append({"utterances": [old]})
            elif mode == "neither_bare":
                frames.append({"utterances": [{"text": "press return", "definite": True}]})
            else:
                frames.append({"text": "press ret"})
                frames.append({"text": "press return"})
            async def _fe(fs=frames):
                for idx, pkt in enumerate(fs):
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST if idx + 1 == len(fs) else 0)
            await st._read(_fe())
            nonrev = [t for t, rev in evs if not rev]
            self.assertEqual(nonrev, ["nice weather", "press return"], (mode, evs))

        # 3. #14: tokenless focus-loss advance & destructive out-of-order replacement both block false done
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=4, speak=False, screenshot="never")

        class _H:
            def __init__(self, outs):
                self.states = []
                self.outs = iter(outs)

            async def call(self, path, body=None):
                return {"ax": True, "screen": True}

            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [
                    {"id": 3, "role": "AXTextField", "name": "Identifier", "x": 3, "y": 0},
                    {"id": 4, "role": "AXTextField", "name": "Memo", "x": 4, "y": 0},
                ]}

            async def status(self, state, text="", steps=None):
                self.states.append((state, text))

            async def note(self, text):
                pass

            async def act(self, op):
                return next(self.outs)

        # 3a. Tokenless ignored write with focused=False advances focus_slot so next tokenless write cannot clear it
        h_adv = _H([
            {"ok": True, "focused": False, "secure": False, "value": None},
            {"ok": True, "focused": True, "secure": False, "value": "Spruce-95", "verified": True},
        ])
        a_adv = agent.Agent(lcfg, h_adv, lambda m: None)
        p_adv = iter([
            {"plan": "Write", "actions": [{"op": "type", "text": "Spruce-95", "replace": True, "enter": False}, {"op": "type", "text": "Spruce-95", "replace": True, "enter": False}], "done": True, "say": "Both fields updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both fields updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Both fields updated"},
        ])
        async def _j_adv(*a0, **kw): return next(p_adv)
        a_adv.planner.json = _j_adv
        self.assertNotEqual(await a_adv.run("Set both to Spruce-95"), "Both fields updated")
        self.assertEqual(h_adv.states[-1][0], "error")

        # 3b. Failed replace -> succeeded append -> retried replace wipes append and blocks done; re-applying append succeeds
        h_ord = _H([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Old [review]", "verified": True, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Report-17", "verified": True, "field_token": 1},
        ])
        a_ord = agent.Agent(lcfg, h_ord, lambda m: None)
        p_ord = iter([
            {"plan": "Edit", "actions": [
                {"op": "type", "id": 3, "text": "Report-17", "replace": True, "enter": False},
                {"op": "type", "text": " [review]", "replace": False, "enter": False},
                {"op": "type", "id": 3, "text": "Report-17", "replace": True, "enter": False},
            ], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j_ord(*a0, **kw): return next(p_ord)
        a_ord.planner.json = _j_ord
        self.assertNotEqual(await a_ord.run("Set to Report-17 [review]"), "Updated")
        self.assertEqual(h_ord.states[-1][0], "error")

        # 3c. Executor._effect fails closed on native receipt (has 'focused') when native withheld 'verified'
        from types import SimpleNamespace
        from glide_brain import executor
        ex = SimpleNamespace()
        _, dead_unv = await executor.ActionExecutorMixin._effect(
            ex,
            {"op": "type", "text": "Harbor-64", "replace": True, "enter": False},
            {"ok": True, "value": "Harbor-64", "secure": False, "focused": False},
            None,
            None,
        )
        self.assertTrue(dead_unv)

    async def test_r33_identical_word_disjoint_partials_endpoint_upgrade_and_multiplicity_appends(self):
        """R33 invariants: identical-word end-only & disjoint-near-start partial separation, same-text endpoint upgrade & stable slot identity, start-only silence echo watermark, and overlapping/repeated erased append multiplicity."""
        from glide_brain import agent, asr, config

        # 1. #12: identical-word reverse end-only, later-end->full, and disjoint near-start (<=300ms) partials preserve earliest interruption
        for mode in ("endonly_rev", "laterend_rev", "disjoint_299"):
            li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
            st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
            li.stream = st
            if mode == "endonly_rev":
                st.record_seq(865 * 32, 1); st.record_seq(435 * 32, 0); st.record_seq(400 * 32, 2)
                pkts = [
                    {"utterances": [{"text": "wait", "start_time": 1300, "end_time": 1700, "definite": False}]},
                    {"utterances": [{"text": "wait", "end_time": 865, "definite": False}]},
                ]
                want_end = 865
            elif mode == "laterend_rev":
                st.record_seq(2200 * 32, 1)
                pkts = [
                    {"utterances": [{"text": "stop", "end_time": 2200, "definite": False}]},
                    {"utterances": [{"text": "stop", "start_time": 800, "end_time": 1500, "definite": False}]},
                ]
                want_end = 1500
            else:
                st.record_seq(2200 * 32, 1)
                pkts = [
                    {"utterances": [{"text": "stop", "start_time": 1549, "end_time": 2200, "definite": False}]},
                    {"utterances": [{"text": "stop", "start_time": 1250, "end_time": 1500, "definite": False}]},
                ]
                want_end = 1500
            async def _fp(ps=pkts):
                for p in ps:
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": p}).encode(), 0)
            await st._read(_fp())
            self.assertEqual(st._first_verbal_seq, 1, mode)
            self.assertEqual(st._first_verbal_end_ms, want_end, mode)

        # 2. #13: thinned initial -> full same-text or cosmetic upgrade -> opposite thinned or untimed silence echo keeps single live slot
        for start_shape, mode in (("end", "same"), ("end", "cosmetic"), ("start", "same"), ("start", "cosmetic"), ("start", "untimed")):
            evs = []
            st = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append((t, st._last_final_slot_key, st._last_final_is_slot_rev)))
            st.flush_partial_on_last = True
            tmap = {"end": (None, 1580), "start": (530, None), "full": (530, 1580), "empty": (None, None)}
            last_shape = "end" if start_shape == "start" else "start"
            def _mk(shape, words="send invoice"):
                a, b = tmap[shape]
                u = {"text": words, "definite": True}
                if a is not None: u["start_time"] = a
                if b is not None: u["end_time"] = b
                return {"text": words, "utterances": [u]}
            async def _send(pkt, last=False):
                async def _ws():
                    yield asr._frame(asr._RESPONSE, json.dumps({"result": pkt}).encode(), asr._LAST if last else 0)
                await st._read(_ws())
            st.record_seq(530 * 32, 1); await _send({"utterances": [{"text": "early spring", "start_time": 0, "end_time": 530, "definite": True}]})
            st.record_seq(1050 * 32, 2); await _send(_mk(start_shape))
            st.record_seq(700 * 32, 0)
            if mode != "untimed":
                await _send(_mk("full", "Send invoice." if mode == "cosmetic" else "send invoice"))
            await _send(_mk("empty" if mode == "untimed" else last_shape), last=True)
            live_slots = [slot for _, slot, rev in evs[1:] if not rev or slot != evs[1][1]]
            self.assertEqual(len(live_slots), 1, (start_shape, mode, evs))

        # 3. #14: overlapping suffix ('-01' in '2027-01') and repeated suffix ('-01' x2) both require full restoration after destructive replace retry
        lcfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        lcfg.update(max_steps=5, speak=False, screenshot="never")

        class _HD:
            def __init__(self, outs):
                self.states = []
                self.outs = iter(outs)
            async def call(self, path, body=None): return {"ax": True, "screen": True}
            async def observe(self, **kw):
                return {"app": "Editor", "window": "Doc", "pid": 111, "elements": [{"id": 3, "role": "AXTextField", "name": "Identifier", "x": 3, "y": 0}]}
            async def status(self, state, text="", steps=None): self.states.append((state, text))
            async def act(self, op): return next(self.outs)

        # 3a. Overlapping suffix '-01' erased by retry of '2027-01' blocks done
        h1 = _HD([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Old-01", "verified": True, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "2027-01", "verified": True, "field_token": 1},
        ])
        a1 = agent.Agent(lcfg, h1, lambda m: None)
        p1 = iter([
            {"plan": "Edit", "actions": [
                {"op": "type", "id": 3, "text": "2027-01", "replace": True, "enter": False},
                {"op": "type", "text": "-01", "replace": False, "enter": False},
                {"op": "type", "id": 3, "text": "2027-01", "replace": True, "enter": False},
            ], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j1(*a0, **kw): return next(p1)
        a1.planner.json = _j1
        self.assertNotEqual(await a1.run("Set date to 2027-01-01"), "Updated")
        self.assertEqual(h1.states[-1][0], "error")

        # 3b. Repeated suffix '-01' x2 erased by retry of '2027': restoring only once blocks done, restoring twice succeeds
        h2 = _HD([
            {"ok": True, "focused": True, "secure": False, "value": None, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Old-01", "verified": True, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "Old-01-01", "verified": True, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "2027", "verified": True, "field_token": 1},
            {"ok": True, "focused": True, "secure": False, "value": "2027-01", "verified": True, "field_token": 1},
        ])
        a2 = agent.Agent(lcfg, h2, lambda m: None)
        p2 = iter([
            {"plan": "Edit", "actions": [
                {"op": "type", "id": 3, "text": "2027", "replace": True, "enter": False},
                {"op": "type", "text": "-01", "replace": False, "enter": False},
                {"op": "type", "text": "-01", "replace": False, "enter": False},
                {"op": "type", "id": 3, "text": "2027", "replace": True, "enter": False},
                {"op": "type", "text": "-01", "replace": False, "enter": False},
            ], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
            {"plan": "Done", "actions": [], "done": True, "say": "Updated"},
        ])
        async def _j2(*a0, **kw): return next(p2)
        a2.planner.json = _j2
        self.assertNotEqual(await a2.run("Set date to 2027-01-01"), "Updated")
        self.assertEqual(h2.states[-1][0], "error")

    async def test_r34_shorter_end_partial_complementary_echo_and_ordered_field_ledger(self):
        """R34 invariants: same-start shorter-end partial update, silent complementary single-endpoint echo reconciliation, and ordered FieldEditLedger across intermediate/second resets, reversed appends, and mid-task carry."""
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: end-only(2120) -> start-only(810) -> full(810..1370) -> full(1650..2120) keeps 1370
        li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
        st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
        li.stream = st
        st.record_seq(2120 * 32, 1)
        for u in (
            {"text": "cancel", "end_time": 2120, "definite": False},
            {"text": "cancel", "start_time": 810, "definite": False},
            {"text": "cancel", "start_time": 810, "end_time": 1370, "definite": False},
            {"text": "cancel", "start_time": 1650, "end_time": 2120, "definite": False},
        ):
            async def _w(seg=u):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await st._read(_w())
        self.assertEqual(st._first_verbal_end_ms, 1370)

        # 2. #13: start-only -> silence -> end-only (and reverse) without bridge emits single live command
        for initial in ("start", "end"):
            evs = []
            s = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append((t, s._last_final_is_slot_rev)))
            s.flush_partial_on_last = True
            s.record_seq(355 * 32, 1)
            async def _p0():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "blue sky", "start_time": 0, "end_time": 355, "definite": True}]}}).encode(), 0)
            await s._read(_p0())
            s.record_seq(950 * 32, 2)
            a, b = ({"start_time": 355}, {"end_time": 1305}) if initial == "start" else ({"end_time": 1305}, {"start_time": 355})
            async def _p1(u=a):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press tab", "utterances": [{"text": "press tab", "definite": True, **u}]}}).encode(), 0)
            await s._read(_p1())
            s.record_seq(850 * 32, 0)
            async def _p2(u=b):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press tab", "utterances": [{"text": "press tab", "definite": True, **u}]}}).encode(), asr._LAST)
            await s._read(_p2())
            nonrev = [t for t, rev in evs if not rev]
            self.assertEqual(nonrev, ["blue sky", "press tab"], (initial, evs))

        # 3. #14: FieldEditLedger preserves exact ordered composition across second reset, intermediate replace, reversed order, and clone/carry
        # 3a. Reversed append order ('2027-12-10' != '2027-10-12') stays unresolved; exact order clears
        l_rev = FieldEditLedger()
        l_rev.record_failure(("tok", 1), "2027", True)
        l_rev.record_success(("tok", 1), "-10", False, "Old-10")
        l_rev.record_success(("tok", 1), "-12", False, "Old-10-12")
        l_rev.record_success(("tok", 1), "2027", True, "2027")
        l_rev.record_success(("tok", 1), "-12", False, "2027-12")
        l_rev.record_success(("tok", 1), "-10", False, "2027-12-10")
        self.assertTrue(l_rev.has_unresolved(("tok", 1)))
        l_rev.record_success(("tok", 1), "2027", True, "2027")
        l_rev.record_success(("tok", 1), "-10", False, "2027-10")
        l_rev.record_success(("tok", 1), "-12", False, "2027-10-12")
        self.assertFalse(l_rev.has_unresolved(("tok", 1)))

        # 3b. Intermediate replace + second reset + clone carry across mid-task update
        l_int = FieldEditLedger()
        l_int.record_failure(("tok", 1), "2027", True)
        l_int.record_success(("tok", 1), "-01", False, "Old-01")
        l_int.record_success(("tok", 1), "-01", False, "Old-01-01")
        l_int = l_int.clone()
        l_int.record_success(("tok", 1), "2027-02", True, "2027-02")
        l_int.record_success(("tok", 1), "2027", True, "2027")
        l_int.record_success(("tok", 1), "-01", False, "2027-01")
        l_int.record_success(("tok", 1), "2027", True, "2027")
        l_int.record_success(("tok", 1), "-01", False, "2027-01")
        self.assertTrue(l_int.has_unresolved(("tok", 1)))
        l_int.record_success(("tok", 1), "-01", False, "2027-01-01")
        self.assertFalse(l_int.has_unresolved(("tok", 1)))

    async def test_r35_replay_tightening_silent_partial_fresh_repeat_and_ledger_order_proof(self):
        """R35 invariants: corrected replay end tightens pre_drop_ms & double-drop bound, silent complementary nondefinite partials suppress without losing fresh repeats, and FieldEditLedger tracks append-first / post-reset suffixes and withholds unproved truncated/secure appends."""
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: replay wider end (0..1400) corrected to 0..700 tightens pre_drop_ms and _max_verbal_partial_end_ms
        li = asr.Listener(config.DEFAULTS, corpus=lambda: [], on_speech=lambda: None, on_partial=lambda t: None, on_final=lambda t: None, log=lambda *a: None)
        st = asr.Stream(config.DEFAULTS, None, li._partial, li._final)
        li.stream = st
        li._verbal_interrupted = True
        st.has_pre_drop_bound = True
        st._pre_drop_exact_end = False
        st._pre_drop_coarse_ms = 1400
        st.pre_drop_ms = 1400
        st.pre_drop_partial = "stop"
        st.record_seq(1400 * 32, 1)
        for u in (
            {"text": "stop", "start_time": 0, "end_time": 1400, "definite": False},
            {"text": "stop", "start_time": 0, "end_time": 700, "definite": False},
        ):
            async def _w(seg=u):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await st._read(_w())
        self.assertEqual(st.pre_drop_ms, 700)
        self.assertEqual(st._first_verbal_end_ms, 700)
        self.assertEqual(st._max_verbal_partial_end_ms, 700)

        # 2. #13: silent complementary nondefinite partial suppressed, while fresh-speech repeat with top text emits
        evs_sil = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs_sil.append(t))
        s1.flush_partial_on_last = True
        s1.record_seq(400 * 32, 1)
        async def _p0(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p0())
        s1.record_seq(600 * 32, 2)
        async def _p1(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p1())
        s1.record_seq(600 * 32, 0)
        async def _p2(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "end_time": 1000, "definite": False}]}}).encode(), asr._LAST)
        await s1._read(_p2())
        self.assertEqual(evs_sil, ["nice weather", "press return"])

        evs_fr = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs_fr.append(t))
        s2.flush_partial_on_last = True
        s2.record_seq(400 * 32, 1); await s2._read(_p0())
        s2.record_seq(600 * 32, 2); await s2._read(_p1())
        s2.record_seq(600 * 32, 0); s2.record_seq(600 * 32, 3)
        async def _p3(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "end_time": 2200, "definite": True}]}}).encode(), asr._LAST)
        await s2._read(_p3())
        self.assertEqual(evs_fr, ["nice weather", "press return", "press return"])

        # 3. #14: append-first out-of-order, post-reset extra suffix, and unproved truncated/secure caret append
        l1 = FieldEditLedger()
        l1.record_failure(("tok", 1), "-E", False)
        l1.record_success(("tok", 1), "-Z", False, "Old draft-Z")
        l1.record_success(("tok", 1), "-E", False, "Old draft-Z-E")
        self.assertTrue(l1.has_unresolved(("tok", 1)))

        l2 = FieldEditLedger()
        l2.record_failure(("tok", 1), "Parcel", True)
        l2.record_success(("tok", 1), "-E", False, "Old draft-E")
        l2.record_success(("tok", 1), "Parcel", True, "Parcel")
        l2.record_success(("tok", 1), "-Z", False, "Parcel-Z")
        l2.record_success(("tok", 1), "Parcel-E", True, "Parcel-E")
        self.assertTrue(l2.has_unresolved(("tok", 1)))
        l2.record_success(("tok", 1), "-Z", False, "Parcel-E-Z")
        self.assertFalse(l2.has_unresolved(("tok", 1)))

        # Caret-moved 401-char append (appended_end=False) stays unresolved; out-of-band tampered before or missing value_sha256 stays unresolved; proved SHA-256 clears
        import hashlib as _hl
        l3 = FieldEditLedger()
        stem401 = "R" * 398 + "7"
        l3.record_failure(("tok", 1), stem401, True)
        l3.record_success(("tok", 1), "-X", False, "Old draft-X")
        l3.record_success(("tok", 1), stem401, True, None, full_replace_verified=True)
        l3.record_success(("tok", 1), "-X", False, None, appended_end=False, before_val=stem401)
        self.assertTrue(l3.has_unresolved(("tok", 1)))
        l3.record_success(("tok", 1), stem401, True, None, full_replace_verified=True)
        l3.record_success(("tok", 1), "-X", False, None, appended_end=True, before_val="R" * 398 + "8")
        self.assertTrue(l3.has_unresolved(("tok", 1)))
        l3.record_success(("tok", 1), stem401, True, None, full_replace_verified=True)
        l3.record_success(("tok", 1), "-X", False, None, appended_end=True, before_val=stem401, before_sha256=_hl.sha256(stem401.encode()).hexdigest())
        self.assertTrue(l3.has_unresolved(("tok", 1)))
        l3.record_success(("tok", 1), stem401, True, None, full_replace_verified=True)
        l3.record_success(
            ("tok", 1),
            "-X",
            False,
            None,
            appended_end=True,
            before_val=stem401,
            before_sha256=_hl.sha256(stem401.encode()).hexdigest(),
            value_sha256=_hl.sha256((stem401 + "-X").encode()).hexdigest(),
        )
        self.assertFalse(l3.has_unresolved(("tok", 1)))

    async def test_r36_asr_narrowing_silent_shift_and_ledger_sha256_order_proof(self):
        import hashlib
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: end-only / shifted-start replay narrowing updates _first_verbal_end_ms AND tightens exact pre-drop bound
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        lis.stream = st
        lis._verbal_interrupted = True
        st.has_pre_drop_bound = True
        st._pre_drop_exact_end = True
        st.pre_drop_ms = 1400
        st._pre_drop_coarse_ms = 1400
        st.pre_drop_partial = "stop"
        st.record_seq(1500 * 32, 1)
        for u in (
            {"text": "stop", "start_time": 0, "end_time": 1400, "definite": False},
            {"text": "Stop!", "end_time": 700, "definite": False},
        ):
            async def _w(seg=u):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await st._read(_w())
        self.assertEqual(st.pre_drop_ms, 700)
        self.assertEqual(st._first_verbal_end_ms, 700)
        self.assertEqual(st._max_verbal_partial_end_ms, 700)

        # 2. #13: silent shifted-timestamp revision suppresses duplicate Return while fresh speech still repeats
        evs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s1.flush_partial_on_last = True
        s1.record_seq(400 * 32, 1)
        async def _p0(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p0())
        s1.record_seq(600 * 32, 2)
        async def _p1(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s1._read(_p1())
        s1.record_seq(600 * 32, 0)
        async def _p2(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "end_time": 980, "definite": False}]}}).encode(), asr._LAST)
        await s1._read(_p2())
        self.assertEqual(evs, ["nice weather", "press return"])
        s1.record_seq(600 * 32, 3)
        async def _p3(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press return", "utterances": [{"text": "press return", "end_time": 2200, "definite": False}]}}).encode(), asr._LAST)
        await s1._read(_p3())
        self.assertEqual(evs, ["nice weather", "press return", "press return"])

        # 3. #14: two failed appends reversed, single failed append mid-word, new failed replace superseding, and SHA-256 >400 proof
        l_rev = FieldEditLedger()
        l_rev.record_failure(1, "-Q4", False)
        l_rev.record_failure(1, "-Rev7", False)
        l_rev.record_success(1, "-Rev7", False, "Old draft-Rev7", appended_end=True, before_val="Old draft")
        l_rev.record_success(1, "-Q4", False, "Old draft-Rev7-Q4", appended_end=True, before_val="Old draft-Rev7")
        self.assertTrue(l_rev.has_unresolved(1))

        l_ins = FieldEditLedger()
        l_ins.record_failure(1, "-Q4", False)
        l_ins.record_success(1, "-Q4", False, "Old draf-Q4t", appended_end=False, before_val="Old draft")
        self.assertTrue(l_ins.has_unresolved(1))

        l_sup = FieldEditLedger()
        l_sup.record_failure(1, "Parcel", True)
        l_sup.record_success(1, "-E", False, "Old draft-E", appended_end=True, before_val="Old draft")
        l_sup.record_failure(1, "Parcel-E-Z", True)
        l_sup.record_success(1, "Parcel-E", True, "Parcel-E", full_replace_verified=True)
        self.assertTrue(l_sup.has_unresolved(1))
        l_sup.record_success(1, "Parcel-E-Z", True, "Parcel-E-Z", full_replace_verified=True)
        self.assertFalse(l_sup.has_unresolved(1))

        h = lambda x: hashlib.sha256(x.encode()).hexdigest()
        stem = "A" * 400 + "7"
        bad_stem = "A" * 400 + "8"
        l_sha = FieldEditLedger()
        l_sha.record_failure(1, stem, True)
        l_sha.record_success(1, "-E", False, "Old draft-E", appended_end=True, before_val="Old draft")
        l_sha.record_success(1, stem, True, None, full_replace_verified=True, value_sha256=h(stem))
        l_sha.record_success(1, "-E", False, None, appended_end=True, before_truncated=True, before_unchanged=True, before_sha256=h(bad_stem), value_sha256=h(bad_stem + "-E"))
        self.assertTrue(l_sha.has_unresolved(1))
        l_sha.record_success(1, stem, True, None, full_replace_verified=True, value_sha256=h(stem))
        l_sha.record_success(1, "-E", False, None, appended_end=True, before_truncated=True, before_sha256=h(stem), value_sha256=h(stem + "-E"))
        self.assertFalse(l_sha.has_unresolved(1))

    async def test_r37_asr_overlap_span_end_and_ledger_retry_baseline(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: overlapping >300ms shift + prefixed replay narrows pre_drop_ms and _first_verbal_end_ms
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        lis.stream = st
        lis._verbal_interrupted = True
        st.has_pre_drop_bound = True
        st._pre_drop_exact_end = True
        st.pre_drop_ms = 1400
        st._pre_drop_coarse_ms = 1400
        st.pre_drop_partial = "stop"
        st.record_seq(1500 * 32, 1)
        for u in (
            {"text": "stop", "start_time": 0, "end_time": 1400, "definite": False},
            {"text": "please stop", "start_time": 320, "end_time": 700, "definite": False},
        ):
            async def _w(seg=u):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await st._read(_w())
        self.assertEqual(st.pre_drop_ms, 700)
        self.assertEqual(st._replay_matched_end_ms, 700)
        self.assertEqual(st._first_verbal_end_ms, 700)

        # 2. #13: overlapping capture-2 echo suppressed even after capture-3 speech begins, and delayed start-only final keeps capture-3 boundary
        evs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s1.flush_partial_on_last = True
        s1.record_seq(400 * 32, 1)
        async def _p0(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p0())
        s1.record_seq(600 * 32, 2)
        async def _p1(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s1._read(_p1())
        s1.record_seq(600 * 32, 0); s1.record_seq(600 * 32, 3)
        async def _p2(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 420, "end_time": 980, "definite": True}]}}).encode(), 0)
        await s1._read(_p2())
        self.assertEqual(evs, ["nice weather", "press return"])

        evs2 = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs2.append(t))
        s2.flush_partial_on_last = True
        s2.record_seq(400 * 32, 1); await s2._read(_p0())
        s2.record_seq(600 * 32, 2); s2.record_seq(600 * 32, 0); s2.record_seq(600 * 32, 3)
        async def _p3(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "definite": True}]}}).encode(), 0)
        await s2._read(_p3())
        self.assertEqual(s2._finalized_audio_ms, 1000)
        async def _p4(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "end_time": 2200, "definite": True}]}}).encode(), asr._LAST)
        await s2._read(_p4())
        self.assertEqual(evs2, ["nice weather", "press return", "press return"])

        # 3. #14: repeated failed replacement preserves trailing suffix; failed append locks pre-edit baseline
        l_rep = FieldEditLedger()
        l_rep.record_failure(1, "Note", True)
        l_rep.record_success(1, "-09", False, "Old draft-09", appended_end=True, before_val="Old draft")
        l_rep.record_failure(1, "Note", True)
        l_rep.record_success(1, "Note", True, "Note", full_replace_verified=True)
        self.assertTrue(l_rep.has_unresolved(1))
        l_rep.record_success(1, "-09", False, "Note-09", appended_end=True, before_val="Note")
        self.assertFalse(l_rep.has_unresolved(1))

        l_mut = FieldEditLedger()
        l_mut.record_failure(1, "-Q4", False, before_val="Old draft", may_have_mutated=True)
        l_mut.record_success(1, "-Q4", False, "Old draft-Q-Q4", appended_end=True, before_val="Old draft-Q")
        self.assertTrue(l_mut.has_unresolved(1))
        l_mut.record_success(1, "-Q4", False, "Old draft-Q4", appended_end=True, before_val="Old draft")
        self.assertFalse(l_mut.has_unresolved(1))

    async def test_r38_replay_subseq_peer_isolation_capture_seq_and_delayed_baseline(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12a: inserted/clipped replay words tighten pre_drop_ms while same-batch peers stay unmerged
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        lis.stream = st
        lis._verbal_interrupted = True
        st.has_pre_drop_bound = True
        st._pre_drop_exact_end = True
        st.pre_drop_ms = 1400
        st._pre_drop_coarse_ms = 1400
        st.pre_drop_partial = "stop now"
        st.record_seq(1500 * 32, 1)
        for u in (
            {"text": "stop now", "start_time": 0, "end_time": 1400, "definite": False},
            {"text": "stop right now", "start_time": 0, "end_time": 700, "definite": False},
        ):
            async def _w(seg=u):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await st._read(_w())
        self.assertEqual(st.pre_drop_ms, 700)
        self.assertEqual(st._first_verbal_end_ms, 700)

        lis2 = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        st2 = asr.Stream(config.DEFAULTS, None, lis2._partial, lis2._final)
        lis2.stream = st2
        st2.record_seq(2200 * 32, 1)
        async def _peers():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "stop", "start_time": 800, "definite": False},
                {"text": "stop signs", "start_time": 1900, "end_time": 2200, "definite": False},
            ]}}).encode(), 0)
        await st2._read(_peers())
        self.assertEqual(st2._first_verbal_partial, "stop")
        self.assertEqual(st2._first_verbal_end_ms, 0)

        # 2. #13: start-only capture 2 and trailing-silence end-only echoes suppressed via capture sequence even after capture 3 begins
        evs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s1.flush_partial_on_last = True
        s1.record_seq(400 * 32, 1)
        async def _p0(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p0())
        s1.record_seq(600 * 32, 2)
        async def _p1(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "definite": True}]}}).encode(), 0)
        await s1._read(_p1())
        s1.record_seq(600 * 32, 0); s1.record_seq(600 * 32, 3)
        async def _p2(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 420, "end_time": 980, "definite": True}]}}).encode(), 0)
        await s1._read(_p2())
        async def _p3(): yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "end_time": 1020, "definite": True}]}}).encode(), 0)
        await s1._read(_p3())
        self.assertEqual(evs, ["nice weather", "press return"])

        # 3. #14: duplicate failed append captures delayed baseline and slot binding resolves composed target
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-Q4", False)
        led.bind_slot(("id", 3), ("tok", 1))
        self.assertNotIn(("tok", 1), led.composed)
        led.record_failure(("tok", 1), "-Q4", False, before_val="Old draft", may_have_mutated=True)
        self.assertEqual(led.composed[led.resolve_target(("id", 3))], "Old draft-Q4")
        led.record_success(("tok", 1), "-Q4", False, "Old draft-Q-Q4", appended_end=True, before_val="Old draft-Q")
        self.assertTrue(led.has_unresolved(("tok", 1)))

    async def test_r39_replay_wording_peer_jitter_untimed_seq_and_ledger_migration(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: simultaneous drop+add replay wording narrows pre_drop_ms and -1ms peer jitter still fires speech_lost
        self.assertTrue(asr._related_replay_utterance("stop now", "please stop"))
        self.assertTrue(asr._related_replay_utterance("stop now", "now stop"))
        self.assertFalse(asr._related_replay_utterance("stop now", "nice weather"))

        lost_calls = []
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        lis.on_speech_lost = lambda cut=None: lost_calls.append(cut)
        st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        lis.stream = st
        lis._verbal_interrupted = True
        st.has_pre_drop_bound = True
        st._pre_drop_exact_end = False
        st.pre_drop_ms = 1100
        st.pre_drop_partial = "stop"
        st.pre_drop_later_peers = ("stop signs",)
        st.record_seq(1100 * 32, 1)
        st.record_seq(700 * 32, 2)
        async def _jitter():
            yield asr._frame(
                asr._RESPONSE,
                json.dumps({"result": {"utterances": [{"text": "stop signs are red", "start_time": 1099, "end_time": 1800, "definite": True}]}}).encode(),
                0,
            )
        await st._read(_jitter())
        self.assertEqual(len(lost_calls), 1)

        # 2. #13: untimed definite inheriting partial (or current capture seq) suppresses exact timed echo on same capture
        evs = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s2.flush_partial_on_last = True
        s2.record_seq(400 * 32, 1)
        s2.record_seq(600 * 32, 2)
        async def _part():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": False}]}}).encode(), 0)
        await s2._read(_part())
        async def _untimed():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "definite": True}]}}).encode(), 0)
        await s2._read(_untimed())
        s2.record_seq(600 * 32, 0)
        s2.record_seq(600 * 32, 3)
        async def _echo():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s2._read(_echo())
        self.assertEqual(evs, ["press return"])

        # 3. #14: slot->token migration + multi-pending append baseline + token-keyed native guards
        led = FieldEditLedger()
        led.record_failure(("init", 0), "-Q4", False)
        led.bind_slot(("init", 0), ("tok", 1))
        led.record_failure(("tok", 1), "-Rev7", False, before_val="Old draft", may_have_mutated=True)
        self.assertEqual(led.composed[("tok", 1)], "Old draft-Q4-Rev7")
        guards = led.native_submit_guards(text="-Rev7", replace=False, is_inline=True)
        self.assertEqual(guards["expect_composed_by_token"]["1"], "Old draft-Q4-Rev7")
        led.record_success(("tok", 1), "-Rev7", False, "Old draft-Rev7", appended_end=True, before_val="Old draft")
        self.assertTrue(led.has_unresolved(("tok", 1)))

    async def test_r40_startonly_singular_peer_inherited_key_and_locked_composed_ledger(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: start-only later peer and singular/inflected peer revisions declare interrupted stop lost
        for seg in (
            {"text": "stop signs are red", "start_time": 1099, "definite": True},
            {"text": "stop sign is red", "start_time": 1099, "end_time": 1800, "definite": True},
        ):
            lost = []
            lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
            lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
            st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
            lis.stream = st
            lis._verbal_interrupted = True
            st.has_pre_drop_bound = True
            st._pre_drop_exact_end = False
            st.pre_drop_ms = 1100
            st.pre_drop_partial = "stop"
            st.pre_drop_later_peers = ("stop signs",)
            st.record_seq(1100 * 32, 1)
            st.record_seq(700 * 32, 2)
            async def _w(u=seg):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [u]}}).encode(), 0)
            await st._read(_w())
            self.assertEqual(len(lost), 1)

        # 2. #13: untimed definite inheriting partial (400..2200) persists key (400, 2200) and deduplicates end-only 2200 echo
        evs = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s2.flush_partial_on_last = True
        s2.record_seq(400 * 32, 1)
        s2.record_seq(600 * 32, 2)
        s2.record_seq(600 * 32, 0)
        s2.record_seq(600 * 32, 3)
        async def _p1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 2200, "definite": False}]}}).encode(), 0)
        await s2._read(_p1())
        async def _p2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "definite": True}]}}).encode(), 0)
        await s2._read(_p2())
        s2.record_seq(600 * 32, 0)
        async def _p3():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "end_time": 2200, "definite": True}]}}).encode(), asr._LAST)
        await s2._read(_p3())
        self.assertEqual(evs, ["press return"])

        # 3. #14: failed repair replacement never overwrites locked composed target; unbound init slot & missing-suffix replace block inline Enter
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-West", False, before_val="Ticket 4102", may_have_mutated=True)
        led.record_failure(("tok", 1), "-9", False, before_val="Ticket 4102-Wes", may_have_mutated=True)
        self.assertEqual(led.composed[("tok", 1)], "Ticket 4102-West-9")
        led.record_failure(("tok", 1), "Ticket 4102-Wes-9", True, may_have_mutated=True)
        self.assertEqual(led.composed[("tok", 1)], "Ticket 4102-West-9")

        led2 = FieldEditLedger()
        led2.record_failure(("init", 0), "-Q4", False)
        blocked_app, _, _ = led2.inline_submit_precheck(("id", 3), text="-Rev7", replace=False)
        blocked_rep, _, _ = led2.inline_submit_precheck(("id", 3), text="Old draft-Rev7", replace=True)
        blocked_emb, _, exp_pend_emb = led2.inline_submit_precheck(("id", 3), text="Invoice-Q4-733-Rev7", replace=True)
        allowed_full, _, exp_pend_full = led2.inline_submit_precheck(("id", 3), text="Old draft-Q4-Rev7", replace=True)
        self.assertTrue(blocked_app)
        self.assertTrue(blocked_rep)
        self.assertFalse(blocked_emb)
        self.assertEqual(exp_pend_emb, "-Q4")
        self.assertFalse(allowed_full)
        self.assertEqual(exp_pend_full, "-Q4")
        cleared = led2.record_success(
            ("tok", 3), "Invoice-Q4-733-Q4-Rev7", True, "Invoice-Q4-733-Q4-Rev7",
            slot=("id", 3), full_replace_verified=True, before_val="Invoice-Q4-733",
        )
        self.assertIn(("init", 0), cleared)
        self.assertFalse(led2.has_unresolved())

    async def test_r41_replayed_peer_subseq_overlap_seqset_and_guard_rejected_ledger(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: replayed distinct peer (no post-drop speech) & inserted-word peer declare interrupted stop lost
        for seg in (
            {"text": "street signs are red", "start_time": 1099, "end_time": 1800, "definite": True},
            {"text": "stop warning signs are red", "start_time": 1099, "end_time": 1800, "definite": True},
        ):
            lost = []
            lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
            lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
            st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
            lis.stream = st
            lis._verbal_interrupted = True
            st.has_pre_drop_bound = True
            st._pre_drop_exact_end = False
            st.pre_drop_ms = 1100
            st.pre_drop_partial = "stop"
            st.pre_drop_later_peers = ("street signs", "stop signs")
            st.record_seq(1800 * 32, 1)  # single physical capture, no post-drop speech
            async def _w(u=seg):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [u]}}).encode(), 0)
            await st._read(_w())
            self.assertEqual(len(lost), 1)

        # 2. #13: +1ms end-only echo on multi-burst capture set {2,3} deduped, and 401..1000 rewording aligns as revision of 400..1000
        evs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: evs.append(t))
        s1.flush_partial_on_last = True
        s1.record_seq(400 * 32, 1)
        s1.record_seq(600 * 32, 2)
        s1.record_seq(600 * 32, 0)
        s1.record_seq(600 * 32, 3)
        async def _pa():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 2200, "definite": False}]}}).encode(), 0)
        await s1._read(_pa())
        async def _pb():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "definite": True}]}}).encode(), 0)
        await s1._read(_pb())
        s1.record_seq(600 * 32, 0)
        s1.record_seq(600 * 32, 4)
        async def _pc():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "end_time": 2201, "definite": True}]}}).encode(), 0)
        await s1._read(_pc())
        self.assertEqual(evs, ["press return"])

        revs = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: revs.append((t, s2._last_final_is_slot_rev, s2._last_final_slot_key)))
        s2.record_seq(400 * 32, 1); s2.record_seq(600 * 32, 2)
        async def _r1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s2._read(_r1())
        async def _r2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "please press return", "start_time": 401, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s2._read(_r2())
        self.assertEqual(revs[1][1], True)
        self.assertEqual(revs[1][2], ("st", 400))

        # 3. #14: guard-rejected longer replacement never alters composed; unbound ("id",3) blocks implicit split Return
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-Q4", False, before_val="Invoice-733", may_have_mutated=True)
        led.record_failure(("tok", 1), "Invoice-733-Q4-Q4", True, guard_rejected=True)
        self.assertEqual(led.composed[("tok", 1)], "Invoice-733-Q4")

        led_u = FieldEditLedger()
        led_u.record_failure(("id", 3), "-Q4", False)
        self.assertTrue(led_u.has_unresolved_for_slot(("init", 0)))
        self.assertFalse(led_u.has_unresolved_for_slot(("id", 4)))

    async def test_r42_peer_drop_capture_rev_inflight_act_and_combined_ledger(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: dropped/replaced/fused later peers, peerless start-only, and terminal top-text malformed end
        for peers, seg in (
            (("stop warning signs",), {"text": "stop signs are red", "start_time": 1099, "end_time": 1800, "definite": True}),
            (("stop lights",), {"text": "stop signs are red", "start_time": 1099, "end_time": 1800, "definite": True}),
            (("stop signs",), {"text": "stopsigns are red", "start_time": 1099, "end_time": 1800, "definite": True}),
            (("street warning signs",), {"text": "street signs are red", "start_time": 1099, "definite": True}),
            (("stop signs",), {"text": "stop signs are red", "start_time": 1099, "end_time": 0, "definite": True}),
        ):
            lost = []
            lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
            lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
            st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
            lis.stream = st
            lis._verbal_interrupted = True
            st.has_pre_drop_bound = True
            st._pre_drop_exact_end = False
            st.pre_drop_ms = 1100
            st.pre_drop_partial = "stop"
            st.pre_drop_later_peers = peers
            async def _w(u=seg):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": u["text"], "utterances": [u]}}).encode(), asr._LAST)
            await st._read(_w())
            self.assertEqual(len(lost), 1, (peers, seg))

        # 2. #13: end-only / untimed wording revisions on same capture align as revisions of original slot
        revs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: revs.append((t, s1._last_final_is_slot_rev, s1._last_final_slot_key)))
        s1.record_seq(400 * 32, 1); s1.record_seq(600 * 32, 2); s1.record_seq(600 * 32, 0)
        async def _e1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s1._read(_e1())
        async def _e2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press the return", "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s1._read(_e2())
        async def _e3():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "please press return", "definite": True}]}}).encode(), 0)
        await s1._read(_e3())
        self.assertEqual(revs[1][1:], (True, ("st", 400)))
        self.assertEqual(revs[2][1:], (True, ("st", 400)))

        # 3. #14: guard-rejected distinct append retained, failed overlong replace blocked, mixed seq-order combined, split_over blocked
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-East", False, before_val="Parcel 506", may_have_mutated=True)
        led.record_failure(("tok", 1), "-B2", False, guard_rejected=True)
        self.assertEqual(led.composed[("tok", 1)], "Parcel 506-East-B2")

        led_ov = FieldEditLedger()
        led_ov.record_failure(("tok", 1), "-East", False, before_val="Parcel 506", may_have_mutated=True)
        led_ov.record_failure(("tok", 1), "Parcel 506-East-East", True)
        self.assertEqual(led_ov.composed[("tok", 1)], "Parcel 506-East")

        led_mix = FieldEditLedger()
        led_mix.record_failure(("init", 0), "-East", False)
        led_mix.record_failure(("tok", 1), "-B2", False, obs_before_val="Parcel-B2-506")
        guards = led_mix.native_submit_guards(slot=("id", 3), text="Parcel-B2-506-East-B2", replace=True, is_inline=True)
        self.assertEqual(guards["expect_composed_by_token"]["1"], "Parcel-B2-506-East-B2")

        led_sp = FieldEditLedger()
        led_sp.record_failure(("tok", 1), "-East", False)
        led_sp.record_success(("tok", 1), "Parcel 506-East-East", True, "Parcel 506-East-East", slot=("id", 3), full_replace_verified=True, before_val="Parcel 506")
        self.assertTrue(led_sp.has_unresolved(("tok", 1)))
        self.assertEqual(led_sp.composed[("tok", 1)], "Parcel 506-East")

    async def test_r43_repeated_peer_terminal_top_in_flight_cancel_and_anchor_ledger(self):
        from glide_brain import asr, config
        from glide_brain.text_utils import FieldEditLedger

        # 1. #12: temporally separate repeated-word partial retained as peer + majority-after bound check
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        st = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        lis.stream = st
        st.record_seq(2600 * 32, 1)
        async def _p_rep():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [
                {"text": "stop", "start_time": 800, "definite": False},
                {"text": "stop", "start_time": 1900, "end_time": 2600, "definite": False},
            ]}}).encode(), 0)
        await st._read(_p_rep())
        self.assertEqual(len(st._seen_verbal_partials), 2)
        self.assertEqual(st._first_verbal_ord, 0)

        lost_maj = []
        lis2 = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        lis2.on_speech_lost = lambda cut=None, _l=lost_maj: _l.append(cut)
        st2 = asr.Stream(config.DEFAULTS, None, lis2._partial, lis2._final)
        lis2.stream = st2
        lis2._verbal_interrupted = True
        st2.has_pre_drop_bound = True
        st2._pre_drop_exact_end = True
        st2.pre_drop_ms = 700
        st2.pre_drop_partial = "stop"
        st2.pre_drop_later_peers = ()
        async def _w_maj():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop signs are red", "start_time": 699, "end_time": 1400, "definite": True}]}}).encode(), 0)
        await st2._read(_w_maj())
        self.assertEqual(len(lost_maj), 1)

        # 2. #13: childless terminal top-text revision keeps original slot, while strictly disjoint command stays separate
        revs = []
        s1 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: revs.append((t, s1._last_final_is_slot_rev, s1._last_final_slot_key)))
        s1.record_seq(400 * 32, 1); s1.record_seq(600 * 32, 2); s1.record_seq(600 * 32, 0)
        async def _c1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s1._read(_c1())
        async def _c2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "press the return"}}).encode(), asr._LAST)
        await s1._read(_c2())
        self.assertEqual(revs[1][1:], (True, ("st", 400)))

        revs2 = []
        s2 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: revs2.append((t, s2._last_final_is_slot_rev)))
        s2.record_seq(400 * 32, 1); s2.record_seq(1200 * 32, 2)
        async def _d1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s2._read(_d1())
        async def _d2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press left", "start_time": 1001, "end_time": 1600, "definite": True}]}}).encode(), 0)
        await s2._read(_d2())
        self.assertEqual(revs2[1], ("press left", False))

        # 3. #14: guard-rejected replace anchors before_val, A-B-A multiplicity preserved, tail fragment rejected, unbound replace isolated
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-NW", False)
        led.record_failure(("tok", 1), "Crate 942-NW-NW", True, slot=("id", 3), before_val="Crate 942", guard_rejected=True)
        self.assertEqual(led.composed[("tok", 1)], "Crate 942-NW")

        led_m = FieldEditLedger()
        for seg in ("-NW", "-Bay7", "-NW"):
            led_m.record_failure(("tok", 1), seg, False, obs_before_val="Crate 942")
        self.assertEqual(led_m.composed[("tok", 1)], "Crate 942-NW-Bay7-NW")

        led_t = FieldEditLedger()
        led_t.record_failure(("tok", 1), "-NW", False)
        led_t.record_failure(("tok", 1), "-Bay7", False)
        led_t.record_success(("tok", 1), "Crate 942-NW-Bay7-NW", True, "Crate 942-NW-Bay7-NW", slot=("id", 3), full_replace_verified=True, before_val="Crate 942")
        self.assertTrue(led_t.has_unresolved(("tok", 1)))

        led_iso = FieldEditLedger()
        led_iso.record_failure(("init", 0), "Juniper-81", True)
        led_iso.bind_slot(("id", 4), ("tok", 2))
        led_iso.record_success(("tok", 2), "Juniper-81", True, "Juniper-81", slot=("id", 4), full_replace_verified=True)
        self.assertTrue(led_iso.has_unresolved())

    async def test_r44_session_isolation_echo_gate_history_open_end_terminal_and_ledger(self):
        import copy
        from glide_brain import asr, captions, config, realtime
        from glide_brain.semantic_gate import TurnVerdict
        from glide_brain.text_utils import FieldEditLedger

        # 1. #2: on_listen_off clears held incomplete clause and prevents cross-session stitching
        cfg = config.at_providers(copy.deepcopy(config.DEFAULTS))
        class _MinHands:
            async def status(self, *_a, **_k):
                return {}
            async def act(self, *_a, **_k):
                return {"ok": True}
            async def observe(self, *_a, **_k):
                return {"app": "Editor", "window": "Draft", "pid": 1, "elements": []}
            async def call(self, *_a, **_k):
                return {}
            async def note(self, *_a, **_k):
                return {}
        h = _MinHands()
        cf = captions.CaptionFront(cfg, h, lambda _m: None, caption=lambda: "")
        cf.listening = True
        held = cf._hold_incomplete_clause("press return and then", TurnVerdict("COMMAND", True, False))
        self.assertTrue(held)
        self.assertEqual(cf._pending_clause, "press return and then")
        cf.on_listen_off()
        self.assertEqual(cf._pending_clause, "")
        self.assertIsNone(cf._pending_timer)
        self.assertEqual(cf._listen_epoch, 1)

        # 2. #3: self-echo while a timed-out partial check is pending keeps actuation gate closed
        cf2 = captions.CaptionFront(cfg, h, lambda _m: None, caption=lambda: "")
        cf2.task_open = True
        cf2.request = "Submit draft"
        cf2.exec_task = asyncio.create_task(asyncio.sleep(5))
        try:
            cf2._speech_frozen = True
            cf2._audio_gate.clear()
            cf2._pending_timeout_checks = 1
            cf2.last_said = "The current status is draft."
            cf2.last_said_at = time.perf_counter()
            cf2.heard("The current status is draft.")
            self.assertFalse(cf2._audio_gate.is_set())
            self.assertTrue(cf2._speech_frozen)
        finally:
            cf2.exec_task.cancel()

        # 3. #6: _cut_into preserves middle delivery instructions past 16,000 characters
        mid_draft = "DELIVERY: Keep as draft. Never send."
        mid_send = "DELIVERY: Send the finished message."
        pad = "Section summary text for reconciliation. " * 300
        req_a = (pad[:10100] + "\n" + mid_draft + "\n" + pad)[:15999]
        req_b = (pad[:10100] + "\n" + mid_send + "\n" + pad)[:15999]
        g_a = realtime.RealtimeFront._cut_into(realtime.RealtimeFront._cut_into(req_a, "use 10pt"), "use 11pt")
        g_b = realtime.RealtimeFront._cut_into(realtime.RealtimeFront._cut_into(req_b, "use 10pt"), "use 11pt")
        self.assertIn(mid_draft, g_a)
        self.assertIn(mid_send, g_b)
        self.assertNotEqual(g_a, g_b)

        # 4. #12: unseen open-ended / untimed replay final over voiced post-bound audio declares pre-drop speech lost
        for seg in (
            {"text": "stop signs are red", "start_time": 699, "end_time": 0, "definite": True},
            {"text": "stop signs are red", "start_time": 675, "definite": True},
            {"text": "street signs are red", "start_time": 699, "definite": True},
            {"text": "stop signs are red", "definite": True},
        ):
            lost = []
            lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
            lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
            s = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
            s.has_pre_drop_bound = True
            s.pre_drop_ms = 700
            s.replay_ms = 1400
            s.pre_drop_partial = "stop"
            s.pre_drop_later_peers = ()
            s._pre_drop_exact_end = True
            s.pre_drop_seq = 1
            s._fed_bytes = 1400 * 32
            s._seq_spans = [(0, 1)]
            lis.stream = s
            lis._verbal_interrupted = True
            async def _rf(seg=seg):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)
            await s._read(_rf())
            self.assertTrue(lost, f"Expected pre-drop speech lost for {seg}")

        # 5. #13: silent terminal revision with reworded top text keeps single revised slot; prefix-stripped cumulative keeps latest slot
        for term_payload in (
            {"text": "please press the return", "utterances": [{"text": "press the return", "start_time": 400, "end_time": 1000, "definite": True}]},
            {"text": "nice weather press the return", "utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}, {"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]},
            {"text": "nice weather press the return", "utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]},
        ):
            outs = []
            st = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs.append((t, st._last_final_slot_key, st._last_final_is_slot_rev)))
            st.record_seq(400 * 32, 1)
            async def _p1():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
            await st._read(_p1())
            st.record_seq(600 * 32, 2)
            async def _p2():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
            await st._read(_p2())
            async def _p3(payload=term_payload):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": payload}).encode(), asr._LAST)
            await st._read(_p3())
            self.assertEqual(len(outs), 3, f"Expected single revision callback for {term_payload}, got {outs}")
            self.assertEqual(outs[2][1], ("st", 400))
            self.assertTrue(outs[2][2])

        # 6. #14: unauthorized extra tail blocked, consecutive identical pre-blocked appends preserved, multi-field unidentified alias requires all fields
        led_tail = FieldEditLedger()
        led_tail.record_failure(("tok", 1), "-H8", False)
        guards_unbound = led_tail.native_submit_guards(
            slot=("id", 3), text="Start-H8-extra", replace=True, is_inline=True, task_text="Append -H8 once. Final must read Start-H8."
        )
        self.assertIn(1, guards_unbound.get("unresolved_tokens", []))
        led_tail.bind_slot(("id", 3), ("tok", 1))
        blk_extra, _, _ = led_tail.inline_submit_precheck(
            ("id", 3), text="Start-H8-extra", replace=True, task_text="Append -H8 once. Final must read Start-H8.", editable_ids=(3, 4)
        )
        self.assertTrue(blk_extra)

        led_rep = FieldEditLedger()
        led_rep.record_failure(("tok", 1), "-H8", False, may_have_mutated=False)
        led_rep.record_failure(("tok", 1), "-H8", False, may_have_mutated=False)
        led_rep.bind_slot(("id", 3), ("tok", 1))
        blk_short, _, _ = led_rep.inline_submit_precheck(("id", 3), text="Start-H8", replace=True, task_text="Append -H8 twice.")
        ok_exact, _, pend_exact = led_rep.inline_submit_precheck(("id", 3), text="Start-H8-H8", replace=True, task_text="Append -H8 twice.")
        self.assertTrue(blk_short)
        self.assertFalse(ok_exact)
        self.assertEqual(pend_exact, "-H8-H8")

        led_alias = FieldEditLedger()
        led_alias.record_failure(("init", 0), "-RD", False)
        led_alias.bind_slot(("id", 4), ("tok", 1))
        led_alias.record_success(("tok", 1), "Cabin 18-RD", True, "Cabin 18-RD", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18", editable_ids=(3, 4))
        self.assertTrue(led_alias.has_unresolved())
        led_alias.bind_slot(("id", 3), ("tok", 2))
        led_alias.record_success(("tok", 2), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", editable_ids=(3, 4))
        self.assertFalse(led_alias.has_unresolved())

    async def test_r45_epoch_timeout_gen_partial_inherit_multi_rev_and_ledger_invariants(self):
        import copy
        from glide_brain import asr, captions, config
        from glide_brain.semantic_gate import TurnVerdict
        from glide_brain.text_utils import FieldEditLedger

        cfg = config.at_providers(copy.deepcopy(config.DEFAULTS))

        class _MinHands:
            async def status(self, *_a, **_k):
                return {}
            async def act(self, *_a, **_k):
                return {"ok": True}
            async def observe(self, *_a, **_k):
                return {"app": "Editor", "window": "Draft", "pid": 1, "elements": []}
            async def call(self, *_a, **_k):
                return {}
            async def note(self, *_a, **_k):
                return {}

        # 1. #2: retired listen_epoch cannot hold incomplete clause or arm timer after on_listen_off()
        cf = captions.CaptionFront(cfg, _MinHands(), lambda _m: None, caption=lambda: "")
        cf.listening = True
        ep0 = cf._listen_epoch
        cf.on_listen_off()
        cf.listening = True
        discarded = cf._hold_incomplete_clause("press return and then", TurnVerdict("COMMAND", True, False), listen_epoch=ep0)
        self.assertTrue(discarded)
        self.assertEqual(cf._pending_clause, "")
        self.assertIsNone(cf._pending_timer)

        # 2. #3: expired timeout classification from older generation never decrements new generation's STOP hold
        cf2 = captions.CaptionFront(cfg, _MinHands(), lambda _m: None, caption=lambda: "")
        old_rel = asyncio.Event()
        new_rel = asyncio.Event()

        async def _cls(txt, **_kw):
            if txt == "weather outside":
                await old_rel.wait()
                return TurnVerdict("BACKGROUND", False, True)
            await new_rel.wait()
            return TurnVerdict("STOP", True, True)

        cf2._classify_utterance = _cls
        cf2.task_open = True
        cf2.request = "Task 1"
        cf2._speech_frozen = True
        cf2._audio_gate.clear()
        cf2.so_far = "weather outside"
        cf2._never_ended()
        self.assertEqual(cf2._pending_timeout_checks, 1)
        cf2.halt()
        cf2._gen += 1
        cf2.task_open = True
        cf2.request = "Task 2"
        cf2._audio_stopped = False
        cf2._speech_frozen = True
        cf2._audio_gate.clear()
        cf2.so_far = "stop"
        cf2._never_ended()
        self.assertEqual(cf2._pending_timeout_checks, 1)
        old_rel.set()
        await asyncio.sleep(0.03)
        self.assertEqual(cf2._pending_timeout_checks, 1)
        self.assertFalse(cf2._audio_gate.is_set())
        new_rel.set()
        await asyncio.sleep(0.03)
        self.assertTrue(cf2._audio_stopped)

        # 3. #12: replayed partial never lends its end timestamp to an open-ended / tail-only final over voiced post-bound audio
        for seg in (
            {"text": "stop signs are red", "start_time": 699, "definite": True},
            {"text": "stop signs are red", "start_time": 699, "end_time": 0, "definite": True},
            {"text": "stop signs are red", "end_time": 1400, "definite": True},
            {"text": "stop signs are red", "definite": True},
        ):
            lost = []
            lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
            lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
            s = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
            s.has_pre_drop_bound = True
            s.pre_drop_ms = 700
            s.replay_ms = 1400
            s.pre_drop_partial = "stop"
            s.pre_drop_later_peers = ()
            s._pre_drop_exact_end = True
            s.pre_drop_seq = 1
            s._fed_bytes = 1400 * 32
            s._seq_spans = [(0, 1)]
            lis.stream = s
            lis._verbal_interrupted = True

            async def _rf(seg=seg):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "start_time": 0, "end_time": 700, "definite": False}]}}).encode(), 0)
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [seg]}}).encode(), 0)

            await s._read(_rf())
            self.assertTrue(lost, f"Expected pre-drop speech lost for reheard partial + {seg}")

        # 4. #13: multi-child silent terminal revisions never emit an unbound extra command; cosmetic earlier child binds to modified trailing slot
        for payload, exp_slot in (
            (
                {"text": "Nice weather. Please press the return.", "utterances": [{"text": "Nice weather.", "start_time": 0, "end_time": 400, "definite": True}, {"text": "Press the return.", "start_time": 400, "end_time": 1000, "definite": True}]},
                ("st", 400),
            ),
            (
                {"text": "please press the return", "utterances": [{"text": "press", "start_time": 400, "end_time": 750, "definite": True}, {"text": "the return", "start_time": 750, "end_time": 1000, "definite": True}]},
                ("st", 400),
            ),
            (
                {"text": "Nice weather. Press the return!", "utterances": [{"text": "Nice weather.", "start_time": 0, "end_time": 400, "definite": True}]},
                ("st", 400),
            ),
        ):
            outs = []
            st = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs.append((t, st._last_final_slot_key, st._last_final_is_slot_rev)))
            st.record_seq(400 * 32, 1)
            async def _s1():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
            await st._read(_s1())
            st.record_seq(600 * 32, 2)
            async def _s2():
                yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
            await st._read(_s2())
            async def _s3(pl=payload):
                yield asr._frame(asr._RESPONSE, json.dumps({"result": pl}).encode(), asr._LAST)
            await st._read(_s3())
            term_outs = outs[2:]
            self.assertTrue(term_outs)
            self.assertTrue(all(rev and slot is not None for _, slot, rev in term_outs), f"Unbound terminal callback: {term_outs}")
            self.assertEqual(term_outs[-1][1], exp_slot)

        # 5. #14: incidental task words rejected, repeated single-append refusal deduplicated, undo/hide fail closed
        task_one = 'Preserve Identifier, append -H8 once. Final Identifier must read exactly "Start-H8". Leave Memo untouched.'
        led_inc = FieldEditLedger()
        led_inc.record_failure(("tok", 1), "-H8", False, task_text=task_one)
        led_inc.bind_slot(("id", 3), ("tok", 1))
        blk_memo, _, _ = led_inc.inline_submit_precheck(("id", 3), text="Start-H8 Memo", replace=True, task_text=task_one)
        self.assertTrue(blk_memo)
        led_inc.record_failure(("tok", 1), "-H8", False, may_have_mutated=False, task_text=task_one)
        blk_single, _, pend_single = led_inc.inline_submit_precheck(("id", 3), text="Start-H8", replace=True, task_text=task_one)
        self.assertFalse(blk_single)
        self.assertEqual(pend_single, "-H8")

        led_uh = FieldEditLedger()
        led_uh.record_failure(("init", 0), "-RD", False, editable_ids=(3, 4))
        led_uh.bind_slot(("id", 4), ("tok", 1))
        led_uh.record_success(("tok", 1), "Cabin 18-RD", True, "Cabin 18-RD", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18", editable_ids=(4,))
        self.assertTrue(led_uh.has_unresolved())
        led_uh.record_success(("tok", 1), "Cabin 18", True, "Cabin 18", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18-RD", editable_ids=(3, 4))
        led_uh.bind_slot(("id", 3), ("tok", 2))
        led_uh.record_success(("tok", 2), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", editable_ids=(3, 4))
        self.assertTrue(led_uh.has_unresolved())

    async def test_r46_midtask_epoch_feed_gate_partial_flush_earlier_rev_and_ledger_invariants(self):
        """Mid-task listener epoch, audio-feed gate arbitration, empty LAST flush, earlier-slot revisions, and draft/append invariants."""
        from glide_brain import asr, captions, config
        from glide_brain.semantic_gate import TurnVerdict
        from glide_brain.text_utils import FieldEditLedger

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Browser", "window": "Doc", "pid": 42, "elements": []}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        # 1. #2: mid-task CORRECTION queued before listen off/on is discarded instead of merging with new session
        cf = captions.CaptionFront(cfg, _Hands(), lambda m: None)
        cf.listening = True
        cf.task_open = True
        cf.request = "Inspect page"
        cf._speech_frozen = True
        cf._audio_gate.clear()
        submitted = []

        async def _fake_submit(text, t, **kw):
            submitted.append(text)

        cf._submit_text = _fake_submit
        ev_entered = asyncio.Event()
        ev_release = asyncio.Event()

        async def _cls_mid(said, **kw):
            if "return" in said:
                ev_entered.set()
                await ev_release.wait()
            return TurnVerdict(intent="CORRECTION", addressed=True, complete=True)

        cf._classify_utterance = _cls_mid
        cf._midtask_q.put_nowait(("press return", "", 0.0, None, 0.0, cf._listen_epoch))
        cf._midtask_worker = asyncio.create_task(cf._drain_midtask_queue())
        await asyncio.wait_for(ev_entered.wait(), 2.0)
        cf.on_listen_off()
        cf.listening = True
        cf._midtask_q.put_nowait(("press left", "", 0.0, None, 0.0, cf._listen_epoch))
        ev_release.set()
        await asyncio.wait_for(cf._midtask_worker, 2.0)
        self.assertEqual(len(submitted), 1)
        self.assertIn("press left", submitted[0])
        self.assertNotIn("press return", submitted[0])

        # 2. #3: _can_release_audio_gate stays False while CaptionFront holds a pending STOP timeout token
        cf2 = captions.CaptionFront(cfg, _Hands(), lambda m: None)
        cf2._gen = 2
        cf2._speech_frozen = True
        cf2._audio_gate.clear()
        cf2._pending_timeout_tokens.add((2, 1))
        self.assertFalse(cf2._can_release_audio_gate())
        cf2._pending_timeout_tokens.clear()
        cf2._speech_frozen = False
        self.assertTrue(cf2._can_release_audio_gate())

        # 3. #12: untimed partial update + empty LAST packet must not inherit pre-drop STOP endpoint
        lost = []
        lis = asr.Listener(config.DEFAULTS, lambda: {}, lambda: None, lambda _: None, lambda _: None)
        lis.on_speech_lost = lambda cut=None, _l=lost: _l.append(cut)
        s = asr.Stream(config.DEFAULTS, None, lis._partial, lis._final)
        s.flush_partial_on_last = True
        s.has_pre_drop_bound = True
        s.pre_drop_ms = 700
        s.replay_ms = 1400
        s.pre_drop_partial = "stop"
        s._pre_drop_exact_end = True
        s.pre_drop_seq = 1
        s._fed_bytes = 1400 * 32
        s._seq_spans = [(0, 1)]
        lis.stream = s
        lis._verbal_interrupted = True

        async def _flush_empty():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "start_time": 0, "end_time": 700, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop signs are red", "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": []}}).encode(), asr._LAST)

        await s._read(_flush_empty())
        self.assertTrue(lost)

        # 4. #13: revising an earlier background child on one capture never attaches command text to slot 0
        outs = []
        st = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs.append((t, st._last_final_slot_key, st._last_final_is_slot_rev)))
        st.record_seq(1000 * 32, 1)

        async def _e1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)

        await st._read(_e1())

        async def _e2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)

        await st._read(_e2())

        async def _e3():
            yield asr._frame(
                asr._RESPONSE,
                json.dumps(
                    {
                        "result": {
                            "text": "Fine weather. Press return.",
                            "utterances": [
                                {"text": "Fine weather.", "start_time": 0, "end_time": 400, "definite": True},
                                {"text": "Press return.", "start_time": 400, "end_time": 1000, "definite": True},
                            ],
                        }
                    }
                ).encode(),
                asr._LAST,
            )

        await st._read(_e3())
        term_outs = outs[2:]
        self.assertFalse(any("return" in txt.lower() and slot == ("st", 0) for txt, slot, _ in term_outs), term_outs)
        self.assertTrue(all(rev for _, _, rev in term_outs), term_outs)

        # 5. #14: prose/prohibition tails rejected, existing-suffix repeat deduped, damaged base anchored, late undo re-opens
        task_k7 = 'Keep the entire Identifier and append -K7 once. Do not append -K7-Z. Final Identifier must read exactly "Lot 29 / Ced-K7".'
        led = FieldEditLedger()
        led.record_failure(("tok", 1), "-K7", False, task_text=task_k7)
        led.bind_slot(("id", 3), ("tok", 1))
        for bad_txt in ("Lot 29 / Ced-K7 once", "Lot 29 / Ced-K7.", "Lot 29 / Ced-K7-Z"):
            blk, _, _ = led.inline_submit_precheck(("id", 3), text=bad_txt, replace=True, task_text=task_k7)
            self.assertTrue(blk, bad_txt)
        led.record_success(("tok", 1), "Lot ", True, "Lot ", slot=("id", 3), full_replace_verified=True, before_val="Lot 29 / Ced", pending_appends_satisfied=False, task_text=task_k7)
        self.assertEqual(led.composed.get(("tok", 1)), "Lot 29 / Ced-K7")

        task_same = 'Keep the entire Identifier and append -K7 once. Final Identifier must read exactly "Lot 29 / -K7-K7".'
        led_ss = FieldEditLedger()
        led_ss.record_failure(("tok", 1), "-K7", False, obs_before_vals=("Lot 29 / -K7", "Old memo"), may_have_mutated=False, task_text=task_same)
        led_ss.record_failure(("tok", 1), "-K7", False, obs_before_vals=("Lot 29 / -K7", "Old memo"), may_have_mutated=False, task_text=task_same)
        self.assertEqual(led_ss.pending.get(("tok", 1)), [("-K7", False)])

        led_lu = FieldEditLedger()
        led_lu.record_failure(("init", 0), "-RD", False, editable_ids=(3, 4))
        led_lu.bind_slot(("id", 4), ("tok", 1))
        led_lu.record_success(("tok", 1), "Cabin 18-RD", True, "Cabin 18-RD", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18", editable_ids=(3, 4))
        led_lu.bind_slot(("id", 3), ("tok", 2))
        led_lu.record_success(("tok", 2), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", editable_ids=(3, 4))
        self.assertFalse(led_lu.has_unresolved())
        led_lu.record_success(("tok", 1), "Cabin 18", True, "Cabin 18", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18-RD", editable_ids=(3, 4))
        self.assertTrue(led_lu.has_unresolved())
        led_lu.record_success(("tok", 1), "Cabin 18-RD", True, "Cabin 18-RD", slot=("id", 4), full_replace_verified=True, before_val="Cabin 18", editable_ids=(3, 4))
        self.assertFalse(led_lu.has_unresolved())

    async def test_r47_per_item_epoch_gate_owner_earlier_final_merged_slot_and_completed_digest(self):
        """Per-item mid-task epochs, unified gate release across late/feed checks, earlier LAST final, merged slot, and completed-target digests."""
        from glide_brain import asr, captions, config
        from glide_brain.semantic_gate import TurnVerdict
        from glide_brain.text_utils import FieldEditLedger, _sha256_hex

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="gpt-realtime-2.1", speak=False, stream=False, verify=False, prewarm=False, confirm_s=0.0)

        class _Hands:
            async def observe(self, **kw):
                return {"app": "Browser", "window": "Doc", "pid": 42, "elements": []}

            async def act(self, op):
                return {"ok": True}

            async def status(self, *a, **kw):
                pass

            async def call(self, *a, **kw):
                return {}

            async def note(self, *a, **kw):
                pass

        # 1. #2: retiring an older batch mid-drain still preserves a fresh-epoch correction queued during drain
        cf = captions.CaptionFront(cfg, _Hands(), lambda m: None)
        cf.listening = True
        cf.task_open = True
        cf.request = "Press Return"
        cf._speech_frozen = True
        cf._audio_gate.clear()
        submitted = []

        async def _fake_sub(text, t, **kw):
            submitted.append(text)

        cf._submit_text = _fake_sub
        ev_bg = asyncio.Event()
        ev_go = asyncio.Event()

        async def _cls_q(said, **kw):
            if "rain" in said:
                ev_bg.set()
                await ev_go.wait()
                return TurnVerdict(intent="BACKGROUND", addressed=False, complete=True)
            return TurnVerdict(intent="CORRECTION", addressed=True, complete=True)

        cf._classify_utterance = _cls_q
        cf._midtask_q.put_nowait(("Use up arrow", "", 0.0, None, 0.0, cf._listen_epoch, True))
        cf._midtask_q.put_nowait(("The rain stopped", "", 0.0, None, 0.0, cf._listen_epoch, True))
        cf._midtask_worker = asyncio.create_task(cf._drain_midtask_queue())
        await asyncio.wait_for(ev_bg.wait(), 2.0)
        cf.on_listen_off()
        cf.listening = True
        cf._midtask_q.put_nowait(("Press left instead", "", 0.0, None, 0.0, cf._listen_epoch, True))
        ev_go.set()
        await asyncio.wait_for(cf._midtask_worker, 2.0)
        self.assertEqual(len(submitted), 1)
        self.assertIn("Press left instead", submitted[0])
        self.assertNotIn("Use up arrow", submitted[0])

        # 2. #3: _late_check_pending holds _audio_gate and reverse caption->feed completion unfreezes cleanly
        cf2 = captions.CaptionFront(cfg, _Hands(), lambda m: None)
        cf2._audio_gate.clear()
        cf2._late_check_pending.add(7)
        self.assertFalse(cf2._can_release_audio_gate())
        cf2._late_check_pending.discard(7)
        cf2._speech_frozen = True
        cf2._audio_feed_busy = 1
        cf2._release_speech_gate_if_idle()
        self.assertTrue(cf2._speech_frozen)
        self.assertFalse(cf2._audio_gate.is_set())
        cf2._audio_feed_busy = 0
        cf2._try_release_audio_gate()
        self.assertFalse(cf2._speech_frozen)
        self.assertTrue(cf2._audio_gate.is_set())

        # 3. #12: earlier LAST final before later partial preserves/flushes later STOP; punctuation child never supplies verbal end
        outs12 = []
        s12 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs12.append((t, s12._last_final_start_ms, s12._last_final_end_ms)))
        s12.flush_partial_on_last = True
        s12.has_pre_drop_bound = True
        s12.pre_drop_ms = 1100
        s12.pre_drop_partial = "stop"
        s12._fed_bytes = 1100 * 32
        s12._seq_spans = [(0, 1)]

        async def _lex():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "start_time": 400, "end_time": 1100, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "hello Sam", "utterances": [{"text": "hello Sam", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), asr._LAST)

        await s12._read(_lex())
        self.assertTrue(outs12 and "stop" in outs12[-1][0].lower(), outs12)

        outs_p = []
        sp = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs_p.append((t, sp._last_final_start_ms, sp._last_final_end_ms)))
        sp.has_pre_drop_bound = True
        sp.pre_drop_ms = 700
        sp.pre_drop_partial = "stop"
        sp._fed_bytes = 1400 * 32
        sp._seq_spans = [(0, 1)]

        async def _punct():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "stop", "start_time": 0, "end_time": 700, "definite": False}]}}).encode(), 0)
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "stop signs are red", "utterances": [{"text": "...", "start_time": 0, "end_time": 700, "definite": True}]}}).encode(), asr._LAST)

        await sp._read(_punct())
        self.assertEqual(outs_p[-1][2], None, outs_p)

        # 4. #13: merged child spanning [0, 1000] binds to trailing finalized slot ("st", 400), not ("st", 0)
        outs13 = []
        s13 = asr.Stream(config.DEFAULTS, None, lambda _: None, lambda t: outs13.append((t, s13._last_final_slot_key, s13._last_final_is_slot_rev)))
        s13.record_seq(1000 * 32, 1)
        async def _c1():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "nice weather", "start_time": 0, "end_time": 400, "definite": True}]}}).encode(), 0)
        await s13._read(_c1())
        async def _c2():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"utterances": [{"text": "press return", "start_time": 400, "end_time": 1000, "definite": True}]}}).encode(), 0)
        await s13._read(_c2())
        async def _c3():
            yield asr._frame(asr._RESPONSE, json.dumps({"result": {"text": "Nice weather. Press return.", "utterances": [{"text": "Nice weather. Press return.", "start_time": 0, "end_time": 1000, "definite": True}]}}).encode(), asr._LAST)
        await s13._read(_c3())
        self.assertEqual(outs13[-1][1], ("st", 400), outs13)
        self.assertTrue(outs13[-1][2])

        # 5. #14: quoted prohibition rejected, pre-existing doubled suffix deduped, identified undo & >400-char digest undo re-open
        t_prohib = 'Keep Identifier and append -K7 once. Do not append "-K7-Z". The final Identifier must read exactly "Lot 29 / Ced-K7".'
        l1 = FieldEditLedger()
        l1.record_failure(("tok", 1), "-K7", False, task_text=t_prohib)
        l1.bind_slot(("id", 3), ("tok", 1))
        blk_p, _, _ = l1.inline_submit_precheck(("id", 3), text="Lot 29 / Ced-K7-Z", replace=True, task_text=t_prohib)
        self.assertTrue(blk_p)

        t_pre2 = 'Keep Identifier and append -K7 once. The final Identifier must read exactly "Lot 29-K7-K7-K7".'
        l2 = FieldEditLedger()
        l2.record_failure(("tok", 1), "-K7", False, obs_before_vals=("Lot 29-K7-K7",), may_have_mutated=False, task_text=t_pre2)
        l2.record_failure(("tok", 1), "-K7", False, obs_before_vals=("Lot 29-K7-K7",), may_have_mutated=False, task_text=t_pre2)
        self.assertEqual(l2.pending.get(("tok", 1)), [("-K7", False)])

        l3 = FieldEditLedger()
        l3.record_failure(("tok", 1), "-RD", False, task_text="Append -RD once to Identifier.")
        l3.bind_slot(("id", 3), ("tok", 1))
        l3.record_success(("tok", 1), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", task_text="Append -RD once to Identifier.")
        self.assertFalse(l3.has_unresolved())
        l3.record_success(("tok", 1), "Port 36", True, "Port 36", slot=("id", 3), full_replace_verified=True, before_val="Port 36-RD", task_text="Append -RD once to Identifier.")
        self.assertTrue(l3.has_unresolved())
        l3.record_success(("tok", 1), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", task_text="Append -RD once to Identifier.")
        self.assertFalse(l3.has_unresolved())

        # >400-char truncated append + undo re-opens via full-value SHA-256 digest
        long_orig = ("Cabin 18 " * 50)[:401]
        h_orig, h_good = _sha256_hex(long_orig), _sha256_hex(long_orig + "-RD")
        l4 = FieldEditLedger()
        l4.record_failure(("init", 0), "-RD", False, editable_ids=(3, 4))
        l4.bind_slot(("id", 4), ("tok", 1))
        l4.record_success(("tok", 1), "-RD", False, None, slot=("id", 4), appended_end=True, before_val=long_orig[:400], before_truncated=True, before_sha256=h_orig, value_sha256=h_good, editable_ids=(3, 4))
        l4.bind_slot(("id", 3), ("tok", 2))
        l4.record_success(("tok", 2), "Port 36-RD", True, "Port 36-RD", slot=("id", 3), full_replace_verified=True, before_val="Port 36", editable_ids=(3, 4))
        self.assertFalse(l4.has_unresolved())
        l4.record_success(("tok", 1), long_orig, True, None, slot=("id", 4), full_replace_verified=True, before_val=(long_orig + "-RD")[:400], before_truncated=True, value_sha256=h_orig, pending_appends_satisfied=False, editable_ids=(3, 4))
        self.assertTrue(l4.has_unresolved())
        l4.record_success(("tok", 1), long_orig + "-RD", True, None, slot=("id", 4), full_replace_verified=True, before_val=long_orig[:400], before_truncated=True, value_sha256=h_good, pending_appends_satisfied=True, editable_ids=(3, 4))
        self.assertFalse(l4.has_unresolved())


if __name__ == "__main__":
    unittest.main()
