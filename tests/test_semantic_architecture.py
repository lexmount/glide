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

        # Acoustic boundary: -8.4 dB vs -8.6 dB must NOT share cache bucket across -8.5 dB threshold.
        v_fg = await gate.classify_turn("keep going", active_task="drafting", acoustic_rel_db=-8.4)
        v_bg = await gate.classify_turn("keep going", active_task="drafting", acoustic_rel_db=-8.6)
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


if __name__ == "__main__":
    unittest.main()
