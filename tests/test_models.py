"""Settings, places and turns, without a Mac or a model.

    brain/.venv/bin/python -m unittest discover -s tests"""
import asyncio
import json
import socket
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))
from glide_brain import asr, captions, config, line, llm, places, realtime  # noqa: E402
from glide_brain.agent import fmt_obs  # noqa: E402
from glide_brain.llm import LLM, parse_json  # noqa: E402
from glide_brain.realtime import UNREACHABLE, RealtimeFront  # noqa: E402

SHOT = {"width": 1280, "height": 800, "pt_per_px": 1.0, "origin_x": 0, "origin_y": 0, "image": ""}


class Settings(unittest.TestCase):
    def load(self, conf="", personal=None, packaged=None):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "glide.conf").write_text(conf)
            (d / "config.json").write_text(json.dumps(personal or {}))
            env = {}
            if packaged is not None:
                (d / "packaged.conf").write_text(packaged)
                env["GLIDE_BUNDLED_CONF"] = str(d / "packaged.conf")
            with mock.patch.object(config, "CONF_PATH", d / "glide.conf"), mock.patch.object(config, "CONFIG_PATH", d / "config.json"), \
                    mock.patch.dict(os.environ, env):
                return config.load(), config.conf()

    def test_default_is_unchanged(self):
        cfg, _ = self.load()
        for role, spec in config.DEFAULTS.items():
            self.assertEqual(cfg[role] if not isinstance(spec, dict) else {**cfg[role], **spec}, cfg[role])

    def test_out_of_the_box_every_model_is_at_its_own_provider(self):
        example = (Path(__file__).resolve().parent.parent / "glide.conf.example").read_text()
        for name, keys in (
            ("deepseek", {"OPENAI_API_KEY"}),
            ("openai", {"OPENAI_API_KEY"}),
            ("volcano", {"ARK_API_KEY"}),
            ("mixed", {"OPENAI_API_KEY", "ARK_API_KEY"}),
        ):
            cfg, conf = self.load(example, {"models": name})
            roles = [cfg[r] for r in config.ROLES] + ([cfg["realtime"]] if cfg["realtime"]["model"] else [])
            self.assertEqual({r["key"] for r in roles}, keys, name)
            self.assertLessEqual(keys, set(conf["keys"]))
        cfg, conf = self.load(example, {"models": "minicpm"})
        self.assertEqual(cfg["realtime"]["key"], "MINICPMO_API_KEY")
        self.assertIn("MINICPMO_API_KEY", conf["keys"])
        self.assertEqual(cfg["realtime"]["url"], "wss://14.17.59.249:18455/v1/realtime")

    def test_a_gateway_for_all(self):
        cfg, _ = self.load('models = "openai"\n[providers.openai]\nbase_url = "https://gw/v1"\n')
        self.assertEqual({cfg[r]["base_url"] for r in config.ROLES}, {"https://gw/v1"})
        self.assertEqual((cfg["realtime"]["url"], cfg["reflex"]["key"]), ("wss://gw/v1/realtime", "OPENAI_API_KEY"))

    def test_volcano_needs_no_other_provider(self):
        # The conf names the usual models one by one; the set replaces them.
        cfg, _ = self.load('models = "volcano"\n[planner]\nmodel = "qwen3.8-flash"\nbase_url = "https://x/v1"\nkey = "K"\n')
        for role in config.ROLES:
            self.assertTrue(cfg[role]["model"].startswith("doubao-"), role)
            self.assertEqual(cfg[role]["key"], "ARK_API_KEY")
            self.assertIn("volces.com", cfg[role]["base_url"])
        self.assertEqual(cfg["realtime"]["model"], "")
        self.assertEqual(cfg["reflex"]["check_s"], 4)

    def test_provider_set_and_personal_settings(self):
        conf = 'models = "volcano"\n[providers.volcano]\nbase_url = "https://gw/v1"\n[sets.mine.precise]\nprovider = "volcano"\nmodel = "m1"\n'
        cfg, _ = self.load(conf)
        self.assertEqual((cfg["precise"]["base_url"], cfg["precise"]["key"]), ("https://gw/v1", "ARK_API_KEY"))
        # What was set for another model does not leak into the set; a set is adjusted in its own table.
        cfg, _ = self.load(conf, {"models": "mine", "precise": {"extra": {"a": 1}}, "vision": {"model": "v"}})
        self.assertEqual((cfg["precise"]["model"], cfg["precise"].get("extra"), cfg["vision"]["model"]), ("m1", None, "v"))
        cfg, _ = self.load(conf, {"sets": {"volcano": {"precise": {"model": "m2"}}}})
        self.assertEqual((cfg["precise"]["model"], cfg["precise"]["coords"]), ("m2", "point"))
        with self.assertRaises(ValueError):
            self.load('models = "nope"')

    def test_a_package_with_keys_is_set_up_for_good(self):
        packaged = '[keys]\nA = "theirs"\n[precise]\nmodel = "p"\n'
        mine = '[keys]\nA = "mine"\n[precise]\nmodel = "q"\n'
        cfg, c = self.load(mine, {"models": "volcano", "vision": {"model": "v"}}, packaged)
        self.assertEqual((c["keys"], cfg["models"]), ({"A": "theirs"}, "volcano"))  # the choice of a set is left
        cfg, _ = self.load(mine, {"models": "nope", "vision": {"model": "v"}}, packaged)
        self.assertEqual((cfg["models"], cfg["precise"]["model"], cfg["vision"]["model"]), ("deepseek", "p", config.DEFAULTS["vision"]["model"]))
        # One without keys is the user's to fill in.
        cfg, c = self.load(mine, {"vision": {"model": "v"}}, '[keys]\nA = ""\n')
        self.assertEqual((c["keys"]["A"], cfg["precise"]["model"], cfg["vision"]["model"]), ("mine", "q", "v"))

    def test_a_slip_names_the_file(self):
        with self.assertRaisesRegex(ValueError, r"^glide\.conf: .*line 2"):
            self.load("[keys]\nA = x\n")


GPT, QWEN, ARK = "OPENAI_API_KEY", "DASHSCOPE_API_KEY", "ARK_API_KEY"
ASR = ("DOUBAO_ASR_APP_ID", "DOUBAO_ASR_ACCESS_TOKEN")


class Fit(unittest.IsolatedAsyncioTestCase):
    """A missing key takes away its own feature and nothing else."""

    def fit(self, models, *keys, packaged=False):
        conf = f'models = "{models}"\n[keys]\n' + "".join(f'{k} = "secret-{k}"\n' for k in keys)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "glide.conf").write_text(conf)
            env = {"GLIDE_BUNDLED_CONF": str(d / "glide.conf")} if packaged else {}
            with mock.patch.object(config, "CONF_PATH", d / ("none" if packaged else "glide.conf")), mock.patch.object(config, "CONFIG_PATH", d / "none"), \
                    mock.patch.dict(os.environ, env, clear=True), mock.patch.object(config.sys, "platform", "test"):  # no Keychain
                cfg = config.fit(config.load())
        self.assertNotIn("secret-", json.dumps(cfg["setup"]))
        return cfg

    def states(self, cfg):
        return "".join({"on": "+", "part": "~", "off": "-"}[f["state"]] for f in cfg["setup"]["features"])

    def test_all_keys(self):
        for models, keys in (("deepseek", (GPT,)), ("openai", (GPT,)), ("volcano", (ARK,)), ("mixed", (GPT, ARK))):
            cfg = self.fit(models, *keys, *ASR)
            self.assertEqual((cfg["off"], self.states(cfg)), ({}, "+++++"), models)
            self.assertEqual({k["set"] for k in cfg["setup"]["keys"]}, {True})
            self.assertEqual((cfg["setup"]["tasks_off"], cfg["setup"]["voice_off"]), ("", ""))

    def test_no_speech_recognition_leaves_typing(self):
        for keys in ((), ASR[:1]):
            cfg = self.fit("openai", GPT, *keys)
            self.assertEqual(cfg["off"], {"voice": [k for k in ASR if k not in keys]})
            self.assertEqual((cfg["realtime"]["model"], cfg["precise"]["model"]), ("", config.DEFAULTS["precise"]["model"]))
            self.assertIn("Typing still works", cfg["setup"]["voice_off"])
            self.assertEqual(self.states(cfg), "+-++")

    def test_no_optional_reflex_key(self):
        # With only GPT key on default deepseek set, all roles work seamlessly with zero extra provider keys.
        cfg = self.fit("deepseek", GPT, *ASR)
        self.assertEqual(cfg["off"], {})
        self.assertEqual(cfg["precise"]["model"], "deepseek-v4.1-flash-1214")
        self.assertEqual(cfg["reflex"]["model"], "deepseek-v4.1-flash-1214")

    def test_nothing_to_work_with(self):
        cfg = self.fit("openai", QWEN, *ASR)
        self.assertEqual(cfg["off"], {"tasks": [GPT], "voice": [GPT], "fast": [GPT]})
        self.assertIn(GPT, cfg["setup"]["tasks_off"])
        self.assertNotIn("Typing", cfg["setup"]["voice_off"])
        self.assertEqual(self.states(cfg), "--")
        self.assertEqual(self.fit("openai")["off"]["tasks"], [GPT])
        missing = {s["name"]: s["missing"] for s in self.fit("openai", ARK, *ASR)["setup"]["sets"]}
        self.assertEqual((missing["volcano"], GPT in missing["openai"]), ([], True))

    def test_no_realtime_model_but_the_rest(self):
        cfg = self.fit("mixed", ARK, *ASR)
        self.assertEqual((cfg["realtime"]["model"], self.states(cfg)), ("", "+~-++"))

    def test_a_package_shows_nothing_of_its_keys(self):
        about = self.fit("deepseek", GPT, *ASR, packaged=True)["setup"]
        self.assertEqual((about["managed"], about["keys"], about["features"], about["conf"]), (True, [], [], ""))
        self.assertEqual([s["name"] for s in about["sets"]], ["deepseek", "openai"])
        self.assertNotIn("API_KEY", json.dumps(about))

    async def test_what_the_user_sees_and_the_model_is_told(self):
        cfg = self.fit("openai", QWEN)
        cfg["realtime"].update(stream=False, fast_route=False)
        h = Hands()
        f = captions.front(cfg, h, lambda m: None)
        f.submit("写一首诗")
        await asyncio.sleep(0.05)
        self.assertEqual((h.states, f.task_open), (["error"], False))
        cfg = self.fit("deepseek", GPT)
        cfg["reflex"]["model"] = ""
        f, whole = captions.front(cfg, h, lambda m: None), RealtimeFront.DRIVE_PROMPT
        self.assertIsInstance(f, captions.CaptionFront)
        self.assertNotIn("reflex", f._drive_prompt())
        self.assertEqual(whole.count("\n") - f._drive_prompt().count("\n"), 1)
        self.assertIn('"repeat"', f._drive_prompt())
        self.assertEqual(await f._reflex("g", {"type": "reflex", "do": "click it"}), (False, None))
        cfg = self.fit("deepseek", GPT)
        self.assertEqual(captions.front(cfg, h, lambda m: None)._drive_prompt(), whole)


class Places(unittest.TestCase):
    POINT = {"coords": "point"}

    def test_every_rewording_finds_its_place(self):
        for a, _ in places.POINT:
            self.assertEqual(RealtimeFront.DRIVE_PROMPT.count(a), 1, a)
        said = places.reword(RealtimeFront.DRIVE_PROMPT, self.POINT)
        self.assertNotIn("x,y", said)
        self.assertNotIn('"x"', said)
        self.assertNotIn("pixel coordinates", said)
        self.assertEqual(places.reword(RealtimeFront.DRIVE_PROMPT, {}), RealtimeFront.DRIVE_PROMPT)

    def test_to_pixels(self):
        f = lambda a: places.to_pixels(a, SHOT)  # noqa: E731
        self.assertEqual(f({"type": "click", "at": "<point>250 500</point>"}), {"type": "click", "x": 320, "y": 400})
        self.assertEqual(f({"type": "click", "at": [250, 500]}), {"type": "click", "x": 320, "y": 400})
        self.assertEqual(f({"type": "click", "x": 250, "y": 500}), {"type": "click", "x": 320, "y": 400})
        self.assertEqual(f({"type": "click", "id": 3, "at": "<point>1 1</point>"}), {"type": "click", "id": 3})
        self.assertEqual(f({"type": "drag", "path": ["<point>0 0</point>", [1000, 1000]]})["path"], [[0, 0], [1280, 800]])
        self.assertEqual(f({"type": "draw", "strokes": [{"ellipse": ["<point>0 0</point>", "<point>500 500</point>"]}]})["strokes"],
                         [{"ellipse": [320, 200, 320, 200]}])
        self.assertEqual(f({"type": "repeat", "do": {"type": "click", "at": "<point>500 500</point>"}})["do"], {"type": "click", "x": 640, "y": 400})
        self.assertEqual(f({"type": "scroll", "id": 2, "dir": "down", "lines": 5}), {"type": "scroll", "id": 2, "dy": -5})
        self.assertEqual(f({"type": "scroll", "dir": "up", "lines": 5}), {"type": "scroll", "dy": 5})
        self.assertNotIn("dy", f({"type": "scroll", "dir": "up"}))
        self.assertEqual(f({"type": "scroll", "dy": -5}), {"type": "scroll", "dy": -5})
        self.assertEqual(f({"type": "key", "combo": "esc"}), {"type": "key", "combo": "esc"})
        for a in ({"type": "click", "at": "<point>250 500</point>"}, {"type": "drag", "path": ["<point>0 0</point>", "<point>1000 1000</point>"]}):
            self.assertEqual(places.as_told(f(a), SHOT, self.POINT), a)

    def test_list_is_on_the_same_scale(self):
        obs = {"elements": [{"id": 1, "role": "按钮", "name": "好", "x": 640, "y": 400}]}
        self.assertIn("@640,400", fmt_obs(obs, SHOT))
        self.assertIn("@500,500", fmt_obs(obs, SHOT, scaled=True))


class Replies(unittest.TestCase):
    def test_actions_survive_a_slip(self):
        acts = {"actions": [{"type": "click", "id": 19}]}
        self.assertEqual(parse_json('{"memo": "click the ">" button", "actions": [{"type": "click", "id": 19}]}'), acts)
        self.assertEqual(parse_json('{"memo": "a\nb", "actions": []}'), {"memo": "a\nb", "actions": []})
        self.assertEqual(parse_json('{"actions": [{"type": "click", "id": 19}]'), acts)  # a bracket short
        self.assertEqual(parse_json('{"actions": []}{"actions": [{"type": "click", "id": 19}]}'), acts)  # said twice
        self.assertIsNone(parse_json('{"actions": [{"type": "click", "x": 245 295}]}'))
        self.assertEqual(parse_json('{"actions": [{"type": "click", "id": 19}, {"wait": "ms": 300}, {"type": "click", "id": 2}]}'), acts)


class Looks(unittest.IsolatedAsyncioTestCase):
    async def test_slips_in_the_list_of_actions(self):
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        f = RealtimeFront(cfg, Hands(), lambda m: None)

        async def act(*a, **k):
            return {"actions": [{"memo": "note", "think": True}, {"type": "click", "id": "3"}, {"type": "type", "id": 3, "text": "x"},
                                {"wait": 300}, "?", {"type": "click", "id": 5}]}
        f.precise.act = act
        self.assertEqual(await f._think("g"), [{"type": "type", "id": 3, "text": "x"}, {"type": "wait", "ms": 300}, {"type": "click", "id": 5}])
        self.assertEqual((f.memo, f.think), ("note", True))


class Listening(unittest.IsolatedAsyncioTestCase):
    async def test_a_word_said_before_the_last_text_came_is_not_lost(self):
        made, heard = [], []

        class Fake:
            error, ended_ms = None, 0

            def __init__(self, cfg, corpus, on_partial, on_final):
                self.on_partial, self.on_final, self.got = on_partial, on_final, b""
                made.append(self)

            def start(self):
                return self

            def feed(self, pcm):
                self.got += pcm

            def end(self):
                pass

            async def wait(self, timeout=0):
                await asyncio.sleep(10)
        with mock.patch.object(asr, "Stream", Fake):
            li = asr.Listener({}, dict, lambda: None, lambda t: None, heard.append)
            li.start()
            li.feed(b"\1" * 32 * 1000)  # a sentence of one second
            li.feed(b"\0" * 32 * 700)
            li.feed(b"\2" * 32 * 300)  # and a word right after it
            made[0].ended_ms = 1000
            made[0].on_final("one")
            li.feed(b"\3" * 32)
            made[0].on_final("two")
            self.assertEqual(heard, ["one", "two"])
            # Persistent stream keeps 100% of audio continuous across utterances with zero reconnect chop.
            self.assertEqual(len(made), 1)
            self.assertTrue(made[0].got.endswith(b"\2" * 32 * 300 + b"\3" * 32))
            li.stop()


    async def test_gives_up_when_refused_but_not_when_offline(self):
        for error, tries in (("asr: InvalidStatus: server rejected WebSocket connection: HTTP 401", 3),
                             ("asr: 45000292 quota exceeded", 3), ("asr: gaierror: no such host", 6)):
            made, gone, rest = [], [], asyncio.sleep

            class Fake:
                ended_ms = 0

                def __init__(self, *a):
                    made.append(self)
                    self.error = error

                def start(self):
                    return self

                def feed(self, pcm):
                    pass

                def end(self):
                    pass

                async def wait(self, timeout=0):
                    if len(made) > 5:
                        await asyncio.Event().wait()

            async def nap(s):
                await rest(0)
            with mock.patch.object(asr, "Stream", Fake), mock.patch.object(asr.asyncio, "sleep", nap):
                li = asr.Listener({}, dict, lambda: None, lambda t: None, lambda t: None, lambda m: None, lambda: gone.append(1))
                li.start()
                await rest(0.05)
                self.assertEqual((len(made), len(gone)), (tries, int(tries == 3)), error)
                li._watch.cancel()
                li.stop()


class Slow(unittest.IsolatedAsyncioTestCase):
    """An answer is late: is it the connection or the model?"""

    async def asyncSetUp(self):
        self.h = Hands()
        self.line = line.Line(self.h, lambda m: None)

    async def wait(self, url, secs, **k):
        await self.line.during(url, asyncio.sleep(secs), **k)
        await asyncio.sleep(0.05)
        return getattr(self.h, "notes", [])

    async def test_nothing_is_said_of_a_quick_answer(self):
        self.assertEqual(await self.wait("https://127.0.0.1:1", 0.3), [])

    async def test_connection_or_model(self):
        # Takes connections, but never answers the TLS handshake: a line that is stuck.
        held = []
        server = await asyncio.start_server(lambda r, w: held.append(w), "127.0.0.1", 0)
        at = f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
        with mock.patch.object(line, "SLOW_S", 0.2):
            t = time.perf_counter()
            self.assertEqual(await self.wait(f"https://{at}/v1", 1.2, late_s=0.1, patient_s=0.2), [line.SLOW, ""])
            self.assertTrue(self.line.was_slow(t))
            self.h.notes, t = [], time.perf_counter()
            self.assertEqual(await self.wait(f"http://{at}/v1", 1.2, late_s=0.1, patient_s=0.2), [line.BUSY, ""])
            self.assertFalse(self.line.was_slow(t))
            self.h.notes = []
            self.assertEqual(await self.wait(f"http://{at}/v1", 0.8, stuck=lambda: True), [line.SLOW, ""])
        for w in held:
            w.close()
        server.close()

    async def test_a_request_that_does_not_get_out_is_stuck(self):
        got = asyncio.Event()

        async def serve(r, w):
            if got.is_set():  # reads it, thinks for long
                while await r.read(65536):
                    pass
            else:  # a line that takes no more data
                await asyncio.sleep(9)
        ear = socket.create_server(("127.0.0.1", 0))
        ear.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)  # or macOS lets it grow until all has arrived
        server = await asyncio.start_server(serve, sock=ear, limit=1024)
        url = f"http://127.0.0.1:{ear.getsockname()[1]}/v1"
        for reads, size in ((False, 20_000_000), (False, 700_000), (True, 700_000)):  # (the smaller fits into the buffers)
            if reads:
                got.set()
            m = LLM({"model": "m", "key": "K", "base_url": url})
            look = asyncio.create_task(m.act("s", "t", "x" * size))
            await asyncio.sleep(2.6)
            self.assertEqual(m.stuck(), not reads, size)
            look.cancel()
            await asyncio.gather(look, return_exceptions=True)
        server.close()


class Typed(unittest.IsolatedAsyncioTestCase):
    async def test_goes_straight_to_the_strong_model(self):
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(speak=False, fast_route=False)
        f, goals = RealtimeFront(cfg, Hands(), lambda m: None), []

        async def drive(goal, turn0, first=None):
            goals.append(goal)
            return "ok", True
        f._drive, f.ws = drive, object()
        f.submit("write a poem")
        await asyncio.sleep(0.2)
        self.assertEqual(goals, ["write a poem"])
        sent = [json.loads(f.outbox.get_nowait())["type"] for _ in range(f.outbox.qsize())]
        self.assertNotIn("response.create", sent)
        self.assertIn("conversation.item.create", sent)


class PushToTalk(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from glide_brain.semantic_gate import FastRoute, SemanticGate, TurnRoute, TurnVerdict

        async def fake_classify(text, *, active_task="", awaiting_answer=False, **kw):
            t = text.strip()
            if t in ("停", "先不弄了"):
                return TurnVerdict("STOP", True, True)
            if t == "嗯" or (t == "可以" and not awaiting_answer):
                return TurnVerdict("BACKCHANNEL", True, True)
            return TurnVerdict("COMMAND", True, True)

        async def fake_route(*a, **kw):
            return FastRoute(mode="plan")

        async def fake_classify_and_route(text, **kw):
            v = await fake_classify(text, **kw)
            return TurnRoute(v, FastRoute(mode="plan"))

        self.goals, self.fronts = [], []
        for model in ("gpt-realtime-2.1", ""):
            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(speak=False, model=model, fast_route=False)
            f = captions.front(cfg, Hands(), lambda m: None)
            f.semantic_gate = SemanticGate(lambda *a: None)
            f.semantic_gate.classify_turn = fake_classify
            f.semantic_gate.route_fast = fake_route
            f.semantic_gate.classify_and_route = fake_classify_and_route
            f.goals = []

            async def drive(goal, turn0, first=None, f=f):
                f.goals.append(goal)
                await asyncio.sleep(0.2)
                return "ok", True
            f._drive, f.ws = drive, object()
            f.installed = ["微信", "WeChat", "微信开发者工具", "企业微信"]
            self.fronts.append(f)

    async def say(self, f, text, held=0.04):
        f.key_down()
        await asyncio.sleep(held)
        await f.key_up(text)
        await asyncio.sleep(0.05)

    async def test_a_change_keeps_what_was_asked_before(self):
        for f in self.fronts:
            await self.say(f, "写一首诗")
            await self.say(f, "改成红色")
            self.assertEqual(len(f.goals), 2)
            self.assertIn("写一首诗", f.goals[1])
            self.assertIn("改成红色", f.goals[1])

    async def test_stop_stops(self):
        for f in self.fronts:
            await self.say(f, "写一首诗")
            await self.say(f, "停")
            await asyncio.sleep(0.3)
            self.assertEqual((len(f.goals), f.task_open, f.hands.states[-1]), (1, False, "stopped"))

    async def test_stop_in_other_words(self):
        for f in self.fronts:
            for said, stops in (("先不弄了", True), ("这个特别长的词是什么意思", False)):
                f.goals.clear()
                await self.say(f, "写一首诗")
                f.hands.states.clear()
                await self.say(f, said)
                await asyncio.sleep(0.35)
                self.assertFalse(f.task_open)
                self.assertEqual("stopped" in f.hands.states, stops, said)
                self.assertEqual("done" in f.hands.states, not stops, said)

    async def test_yes_to_a_question_is_an_answer(self):
        for f in self.fronts:
            await f._finish("要现在发出去吗？")
            await self.say(f, "可以")
            self.assertEqual(f.goals, ["可以"])
            await asyncio.sleep(0.3)
            await self.say(f, "可以")
            self.assertEqual(len(f.goals), 1)

    async def test_nothing_said_goes_on(self):
        for f in self.fronts:
            await self.say(f, "写一首诗")
            await self.say(f, "嗯")
            await asyncio.sleep(0.3)
            self.assertEqual((f.goals[1:], f.task_open), (["写一首诗"], False))
            await self.say(f, "")
            await asyncio.sleep(0.1)
            self.assertEqual((len(f.goals), f.hands.states[-1]), (2, "idle"))

    async def test_the_app_that_was_named(self):
        f = self.fronts[0]
        for said, app in (("微信", "微信"), ("微信开发者工具", "微信开发者工具"), ("微信开发", "微信开发者工具"), ("企业微信", "企业微信"),
                          ("wechat", "WeChat"), ("微信然后", "微信"), ("微", None), ("日历", None)):
            self.assertEqual(f.resolve_app(said), app, said)


class Verdicts(unittest.IsolatedAsyncioTestCase):
    async def test_a_question_in_the_middle_ends_the_task_only_if_they_said_so(self):
        for kind, goes_on in (("command", True), ("stop", False)):
            cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
            cfg["realtime"].update(speak=False)
            f, goals = RealtimeFront(cfg, Hands(), lambda m: None), []

            async def drive(goal, turn0, first=None):
                goals.append(goal)
                return "ok", True

            async def judge():
                return kind
            f._drive = drive
            f.request, f.task_open = "写一首诗", True
            f.set_aside = {k: getattr(f, k) for k in f.TASK}
            f.said, f.by_voice, f.meant, f.steps = "这个特别长的词是什么意思", True, asyncio.create_task(judge()), []
            await f._execute([], "是形容很长的意思。")
            await asyncio.sleep(0.05)
            self.assertEqual(len(goals), int(goes_on), kind)


class Claims(unittest.IsolatedAsyncioTestCase):
    async def test_nothing_done_is_not_done(self):
        # Structured `outcome="acted"` with 0 executed steps triggers a re-check (zero regex!);
        # `outcome="answered"` / `outcome="already_done"` finishes immediately.
        for outcome, say, looks in (
            ("acted", "已删除 Rosella 的邮件", 2),
            ("acted", "Deleted the email", 2),
            ("answered", "第一条是苹果", 1),
            ("already_done", "The first one is already red", 1),
        ):
            f = RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), Hands(), lambda m: None)
            f.request, n = "x", []

            async def think(goal, *a, **k):
                n.append(1)
                if len(n) == 1:
                    return [{"type": "done", "outcome": outcome, "say": say}]
                return [{"type": "done", "outcome": "already_done", "say": "原本就已经如此"}]
            f._think_fresh = think
            await f._drive("x", 0)
            self.assertEqual(len(n), looks, say)


    async def test_what_never_worked_is_not_done(self):
        """A drawing that left no trace, a click, then "drawn": it has to look again, and others check."""
        draw, click = {"type": "draw", "strokes": []}, {"type": "click", "x": 1, "y": 1}
        for plan, later_works, looks, trusted in (([[draw], [click]], False, 4, False), ([[draw], [draw]], True, 3, True)):
            f = RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), Hands(), lambda m: None)
            f.request, f.said, f.steps, n, tries = "画一个猪头", "画一个猪头", ["x"], [], []

            async def think(goal, *a, **k):
                n.append(1)
                return plan[len(n) - 1] if len(n) <= len(plan) else [{"type": "done", "say": "画好了"}]

            async def act(x):
                if x["type"] == "draw":
                    tries.append(1)
                    return "画 3 笔", "", not (later_works and len(tries) > 1)
                return "点击", "成功，画面有变化", False
            f._think_fresh, f._drive_act = think, act
            _, seen_done = await f._drive("x", 0)
            self.assertEqual((len(n), seen_done), (looks, trusted))


class Overheard(unittest.IsolatedAsyncioTestCase):
    async def test_talk_in_the_room_is_not_dictation(self):
        for kind, acted in (("chat", 0), ("command", 1)):
            f = RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), Hands(), lambda m: None)

            async def judge(*a):
                return kind

            async def perform(op, irreversible=False):
                done.append(op)
                return True, "ok", False
            done, f._perform = [], perform
            f.by_voice, f.said, f.task_open = True, "x", True
            with mock.patch.object(realtime, "intent", judge):
                f._judge("x")
                await f._execute([{"name": "type_text", "call_id": "1", "arguments": '{"text": "x"}'},
                                  {"name": "done", "call_id": "2", "arguments": '{"say": "好了"}'}], "")
            self.assertEqual(len(done), acted, kind)


class Voice(unittest.IsolatedAsyncioTestCase):
    def front(self, caption=""):
        f = RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), Hands(), lambda m: None, caption=lambda: caption)
        f.by_voice, f.task_open = True, True
        return f

    async def test_stop_via_semantic_gate(self):
        from glide_brain.semantic_gate import FastRoute, TurnRoute, TurnVerdict

        for said, intent_kind, asked in (("停下", "STOP", 0), ("停一下。", "STOP", 0), ("停车场在哪", "QUESTION", 1)):
            f, n = self.front(said), []
            f.rt["fast_route"] = False

            async def fake_classify(*a, intent_kind=intent_kind, **kw):
                return TurnVerdict(intent_kind, True, True)

            async def fake_route(*a, **kw):
                return FastRoute("plan")

            async def ask():
                n.append(1)

            f.semantic_gate.classify_turn = fake_classify
            f.semantic_gate.route_fast = fake_route
            f._ask_when_free, f.caption_at, f.request = ask, 1.0, "写诗"
            f._judge = f._head_start = lambda *a: None
            await f._respond(None)
            self.assertEqual((len(n), f.task_open), (asked, bool(asked)), said)

    async def test_a_sentence_the_session_missed_is_judged_too(self):
        for kind, sent in (("chat", 0), ("command", 1)):
            f, n = self.front(), []

            async def judge(*a):
                return kind

            async def submit(text, t):
                n.append(text)

            f._submit_text, f.ws, f.t_connected, f.t_halt = submit, object(), -100.0, -100.0
            f.t_commit, f.t_speech_start, f.t_stop = -100.0, -1.0, 0.0
            with mock.patch.object(realtime, "intent", judge):
                f.heard("今天好累")
                await asyncio.sleep(1.5)
            self.assertEqual(len(n), sent, kind)

    async def test_the_request_itself_is_not_typed(self):
        for text, typed in (("在便签里写一首八行的诗", 0), ("春天来了", 1)):
            f, ops, more = self.front(), [], []

            async def perform(op, irreversible=False):
                ops.append(op)
                return True, "ok", False

            async def take_over(goal, first=None):
                more.append(goal)
            f._perform, f._take_over, f.request, f.said, f.hint = perform, take_over, "在便签里写首八行诗。", "在便签里写首八行诗。", "在便签里写一首八行的诗"
            await f._execute([{"name": "type_text", "call_id": "1", "arguments": json.dumps({"text": text})}], "")
            self.assertEqual((len(ops), len(more)), (typed, 1), text)


class English(unittest.TestCase):
    def test_the_home_page_is_in_english(self):
        root = Path(__file__).resolve().parent.parent
        for f in ("README.md", "glide.conf.example"):
            for n, text in enumerate((root / f).read_text().splitlines(), 1):
                self.assertNotRegex(text, "[\u3000-\u30ff\u4e00-\u9fff\uff00-\uffef]", f"{f}:{n}")


class Aloud(unittest.TestCase):
    def test_answers_are_read_not_only_announced(self):
        two = "机器学习就是让计算机通过数据自己“学规律”的方法，而不是把所有规则都手写出来。\n\n简单说，就是给它很多例子，它会找出模式。"
        self.assertEqual(realtime.aloud(two), two.replace("\n\n", ""))
        self.assertEqual(realtime.aloud("Pi is about 3.14. It never ends."), "Pi is about 3.14. It never ends.")
        long = "".join(f"这是第{n}句，说得不长也不短，刚刚好。" for n in range(20))
        said = realtime.aloud(long)
        self.assertTrue(said.startswith("这是第0句") and said.endswith("刚刚好。 ...") and len(said) < 125, said)
        self.assertLess(len(realtime.aloud("长" * 500)), 125)


class Rambling(unittest.IsolatedAsyncioTestCase):
    async def test_asked_again_with_thinking(self):
        m = LLM({"model": "m", "key": "K", "base_url": "http://x", "api": "chat", "think_extra": {"thinking": "on"}})
        bodies = []

        async def stream(body, started):
            bodies.append(body)
            started.set()
            return (None, {}, "thinks aloud instead of answering", False) if len(bodies) == 1 else ({"actions": []}, {}, "", False)
        m._stream = stream
        self.assertEqual(await m.act("s", "t", None), {"actions": []})
        self.assertNotIn("thinking", bodies[0])
        self.assertEqual((bodies[1]["thinking"], bodies[1]["max_tokens"]), ("on", 6000))

    async def test_thinking_has_an_end(self):
        for effort in (None, "medium"):  # after thinking aloud, and when thinking from the start
            spec = {"model": "m", "key": "K", "base_url": "http://x", "api": "chat", "extra": {"thinking": "off"}, "think_extra": {"thinking": "on"}}
            llm_, bodies = LLM(spec), []

            async def stream(body, started):
                bodies.append(body)
                if body["thinking"] == "on":
                    started.set()
                    await asyncio.sleep(60)
                return (None, {}, "thinks aloud instead of answering", False) if len(bodies) == 1 else ({"actions": []}, {}, "", False)
            llm_._stream = stream
            with mock.patch.object(llm, "THINK_S", 0.05):
                self.assertEqual(await llm_.act("s", "t", None, effort=effort), {"actions": []})
            self.assertEqual([b["thinking"] for b in bodies], ["on", "off"] if effort else ["off", "on", "off"])
            self.assertIn("Stop reasoning", bodies[-1]["messages"][-1]["content"])


class Hands:
    def __init__(self):
        self.states = []

    async def observe(self, **k):
        return {"app": "TextEdit", "window": "w", "pid": 7, "elements": [], "apps": []}

    async def call(self, path, body=None):
        return {"pid": 7, "apps": ["TextEdit"], "own_pid": 1}

    async def act(self, op):
        return {"ok": True}

    async def status(self, state, text=None, steps=None):
        self.states.append(state)

    async def note(self, text):
        self.notes = [*getattr(self, "notes", []), text]


class Turns(unittest.IsolatedAsyncioTestCase):
    """The front without a realtime model: SemanticGate governs interrupt, stop, chat, and start."""

    async def asyncSetUp(self):
        from glide_brain.semantic_gate import FastRoute, TurnRoute, TurnVerdict

        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, head_start=False, fast_route=False)
        self.said, self.kind, self.drives, self.log = "", "command", [], []
        self.f = captions.front(cfg, Hands(), self.log.append, caption=lambda: self.said)
        self.assertIsInstance(self.f, captions.CaptionFront)

        async def fake_classify(text, *, partial_hint="", **kw):
            if self.kind == "stop":
                return TurnVerdict("STOP", True, True)
            if self.kind == "chat":
                return TurnVerdict("SIDE_TALK", False, True)
            return TurnVerdict("COMMAND", True, True)

        async def fake_route(*a, **kw):
            return FastRoute("plan")

        async def fake_classify_and_route(text, **kw):
            v = await fake_classify(text, **kw)
            return TurnRoute(v, FastRoute("plan"))

        self.f.semantic_gate.classify_turn = fake_classify
        self.f.semantic_gate.route_fast = fake_route
        self.f.semantic_gate.classify_and_route = fake_classify_and_route

        async def drive(goal, turn0, first=None):
            self.drives.append(goal)
            await asyncio.sleep(0.2)
            return "好了", True
        self.f._drive = drive

        async def reach():
            pass
        self.f._reach = reach
        self.f.start()
        await asyncio.sleep(0.05)

    async def asyncTearDown(self):
        self.f.stop()

    async def say(self, text, kind="command", wait=0.1):
        self.kind = kind
        self.said = text[:1]
        self.f.partial(self.said)
        await asyncio.sleep(0.02)
        self.said = text
        self.f.heard(text)
        await asyncio.sleep(wait)

    async def test_request(self):
        await self.say("写一首诗", wait=0.45)
        self.assertEqual(self.drives, ["写一首诗"])
        self.assertEqual(self.f.past[-1]["result"], "好了")

    async def test_chat_is_ignored(self):
        await self.say("今天好累", "chat", 0.25)
        self.assertEqual((self.drives, self.f.task_open), ([], False))

    async def test_task_survives_chat_and_nods(self):
        # Full-duplex freeze-actuation-preserve-inference: ignored chat/nods do NOT cancel
        # and restart the running task (zero wasted replanning!) and the task completes cleanly.
        for words, kind in (("我在跟别人说话", "chat"), ("嗯", "chat")):
            self.drives.clear()
            await self.say("写一首诗")
            await self.say(words, kind, 0.5)
            self.assertEqual(self.drives, ["写一首诗"], words)
            self.assertEqual(self.f.past[-1]["request"], "写一首诗")

    async def test_correction_knows_the_task(self):
        await self.say("写一首诗")
        await self.say("不对，改成写一封信", wait=0.45)
        self.assertEqual(len(self.drives), 2)
        self.assertIn("写一首诗", self.drives[1])
        self.assertIn("改成写一封信", self.drives[1])

    async def test_stop(self):
        for words, kind in (("停", "stop"), ("先这样吧别弄了", "stop")):
            self.f.past.clear()
            await self.say("写一首诗")
            await self.say(words, kind, 0.45)
            self.assertEqual((self.f.task_open, self.f.past, self.f.set_aside), (False, [], None), words)

    async def test_stop_that_the_final_text_misheard(self):
        from glide_brain.semantic_gate import FastRoute, TurnRoute, TurnVerdict
        # Partial ASR hint ("停下") is passed to SemanticGate alongside misheard final ("听下。")
        seen_partials = []

        async def partial_aware_classify(text, *, partial_hint="", **kw):
            seen_partials.append((partial_hint, text))
            if partial_hint == "停下":
                return TurnVerdict("STOP", True, True)
            return TurnVerdict("COMMAND", True, True)

        async def partial_aware_cr(text, **kw):
            return TurnRoute(await partial_aware_classify(text, **kw), FastRoute("plan"))

        orig_ct = self.f.semantic_gate.classify_turn
        orig_cr = self.f.semantic_gate.classify_and_route
        self.f.semantic_gate.classify_turn = partial_aware_classify
        self.f.semantic_gate.classify_and_route = partial_aware_cr
        try:
            for partial, final, stops in (("停下", "听下。", True), ("停", "停车场在哪", False), ("打开", "打开", False)):
                self.f.past.clear()
                self.drives.clear()
                await self.say("写一首诗")
                self.f.partial(partial)
                self.said = final
                self.f.heard(final)
                await asyncio.sleep(0.45)
                self.assertEqual(len(self.drives), 1 if stops else 2, final)
        finally:
            self.f.semantic_gate.classify_turn = orig_ct
            self.f.semantic_gate.classify_and_route = orig_cr
        self.assertIn(("停下", "听下。"), seen_partials)

    async def test_sentence_that_never_ends(self):
        # Unfinished ambient partial preserves in-flight inference and resumes cleanly on timeout.
        self.f.QUIET_S = 0.1
        await self.say("写一首诗")
        self.f.partial("那个")
        await asyncio.sleep(0.6)
        self.assertEqual(self.drives, ["写一首诗"])
        self.assertEqual(self.f.past[-1]["request"], "写一首诗")

    async def test_no_network_is_said_plainly(self):
        async def drive(*a):
            raise RuntimeError("m: ConnectError: All connection attempts failed")
        self.f._drive = drive
        told = []

        async def status(state, text=None, steps=None):
            told.append(text)
        self.f.hands.status = status
        self.f.submit("write a poem")
        await asyncio.sleep(0.4)
        self.assertIn(UNREACHABLE, told)

    async def test_typed(self):
        self.f.submit("write a poem")
        await asyncio.sleep(0.6)
        self.assertEqual(self.drives, ["write a poem"])


if __name__ == "__main__":
    unittest.main()
