"""Settings, places and turns, without a Mac or a model.

    brain/.venv/bin/python -m unittest discover -s tests"""
import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))
from glide_brain import asr, captions, config, duplex, line, llm, places, realtime  # noqa: E402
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
        for name, keys in (("openai", {"OPENAI_API_KEY", "DASHSCOPE_API_KEY"}), ("volcano", {"ARK_API_KEY"}),
                           ("mixed", {"OPENAI_API_KEY", "DASHSCOPE_API_KEY", "ARK_API_KEY"})):
            cfg, conf = self.load(example, {"models": name})
            roles = [cfg[r] for r in config.ROLES] + ([cfg["realtime"]] if cfg["realtime"]["model"] else [])
            self.assertEqual({r["key"] for r in roles}, keys, name)
            self.assertLessEqual(keys, set(conf["keys"]))
        cfg, _ = self.load()
        self.assertEqual(cfg["realtime"]["url"], "wss://api.openai.com/v1/realtime")

    def test_a_gateway_for_all(self):
        cfg, _ = self.load('[providers.openai]\nbase_url = "https://gw/v1"\n[providers.qwen]\nbase_url = "https://gw/v1"\nkey = "OPENAI_API_KEY"\n')
        self.assertEqual({cfg[r]["base_url"] for r in config.ROLES}, {"https://gw/v1"})
        self.assertEqual((cfg["realtime"]["url"], cfg["reflex"]["key"]), ("wss://gw/v1/realtime", "OPENAI_API_KEY"))

    def test_volcano_needs_no_other_provider(self):
        # The team conf names the usual models one by one; the set replaces them.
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
        self.assertEqual((cfg["models"], cfg["precise"]["model"], cfg["vision"]["model"]), ("openai", "p", config.DEFAULTS["vision"]["model"]))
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
        for models, keys in (("openai", (GPT, QWEN)), ("volcano", (ARK,)), ("mixed", (GPT, QWEN, ARK))):
            cfg = self.fit(models, *keys, *ASR)
            self.assertEqual((cfg["off"], self.states(cfg)), ({}, "+++++"), models)
            self.assertEqual({k["set"] for k in cfg["setup"]["keys"]}, {True})
            self.assertEqual((cfg["setup"]["tasks_off"], cfg["setup"]["voice_off"]), ("", ""))

    def test_no_speech_recognition_leaves_typing(self):
        for keys in ((), ASR[:1]):
            cfg = self.fit("openai", GPT, QWEN, *keys)
            self.assertEqual(cfg["off"], {"voice": [k for k in ASR if k not in keys]})
            self.assertEqual((cfg["realtime"]["model"], cfg["precise"]["model"]), ("", config.DEFAULTS["precise"]["model"]))
            self.assertIn("可以照常打字", cfg["setup"]["voice_off"])
            self.assertEqual(self.states(cfg), "+-++")

    def test_no_qwen(self):
        cfg = self.fit("openai", GPT, *ASR)
        self.assertEqual(list(cfg["off"]), ["fast"])
        self.assertEqual((cfg["planner"]["model"], cfg["planner"]["key"], cfg["reflex"]["model"]), ("gpt-6-luna", GPT, ""))
        self.assertEqual((cfg["realtime"]["model"], self.states(cfg), cfg["judge_s"]), ("gpt-realtime-2.1", "++-+~", 4))

    def test_nothing_to_work_with(self):
        cfg = self.fit("openai", QWEN, *ASR)
        self.assertEqual(cfg["off"], {"tasks": [GPT], "voice": [GPT]})
        self.assertIn(GPT, cfg["setup"]["tasks_off"])
        self.assertNotIn("打字", cfg["setup"]["voice_off"])
        self.assertEqual(self.states(cfg), "--")
        self.assertEqual(self.fit("openai")["off"]["tasks"], [GPT])
        missing = {s["name"]: s["missing"] for s in self.fit("openai", ARK, *ASR)["setup"]["sets"]}
        self.assertEqual((missing["volcano"], GPT in missing["openai"]), ([], True))  # another set would do

    def test_no_realtime_model_but_the_rest(self):
        cfg = self.fit("mixed", ARK, *ASR)
        self.assertEqual((cfg["realtime"]["model"], self.states(cfg)), ("", "+~-++"))

    def test_full_duplex(self):
        for models, keys in (("doubao", (ARK, *ASR)), ("doubao-gpt", (GPT, QWEN, *ASR))):
            cfg = self.fit(models, *keys)
            self.assertEqual((cfg["off"], self.states(cfg), cfg["realtime"]["model"]), ({}, "++++", "1.2.6.1"), models)
        self.assertEqual(self.fit("doubao", ARK)["off"], {"voice": [*ASR]})

    def test_a_package_shows_nothing_of_its_keys(self):
        about = self.fit("openai", GPT, QWEN, *ASR, packaged=True)["setup"]
        self.assertEqual((about["managed"], about["keys"], about["features"], about["conf"]), (True, [], [], ""))
        self.assertEqual([s["name"] for s in about["sets"]], ["openai", "doubao-gpt"])  # the others have no keys in it
        self.assertNotIn("API_KEY", json.dumps(about))

    async def test_what_the_user_sees_and_the_model_is_told(self):
        cfg = self.fit("openai", QWEN)
        cfg["realtime"].update(stream=False)
        h = Hands()
        f = captions.front(cfg, h, lambda m: None)
        f.submit("写一首诗")
        await asyncio.sleep(0.05)
        self.assertEqual((h.states, f.task_open), (["error"], False))
        cfg = self.fit("openai", GPT)
        f, whole = captions.front(cfg, h, lambda m: None), RealtimeFront.DRIVE_PROMPT
        self.assertIsInstance(f, captions.CaptionFront)
        self.assertNotIn("reflex", f._drive_prompt())
        self.assertEqual(whole.count("\n") - f._drive_prompt().count("\n"), 1)
        self.assertIn('"repeat"', f._drive_prompt())
        self.assertEqual(await f._reflex("g", {"type": "reflex", "do": "click it"}), (False, None))
        cfg = self.fit("openai", GPT, QWEN)
        self.assertEqual(captions.front(cfg, h, lambda m: None)._drive_prompt(), whole)


class Places(unittest.TestCase):
    POINT = {"coords": "point"}

    def test_every_rewording_finds_its_place(self):
        for a, _ in places.POINT:
            self.assertEqual(RealtimeFront.DRIVE_PROMPT.count(a), 1, a)
        said = places.reword(RealtimeFront.DRIVE_PROMPT, self.POINT)
        self.assertNotIn("x,y", said)
        self.assertNotIn('"x"', said)
        self.assertNotIn("像素坐标", said)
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
        self.assertEqual(f({"type": "scroll", "dir": "up"}), {"type": "scroll", "dy": 5})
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
            made[0].on_final("two")  # the old session finds the word too: once is enough
            li.feed(b"\3" * 32)
            made[1].on_final("two")
            self.assertEqual(heard, ["one", "two"])
            self.assertEqual(made[1].got, b"\0" * 32 * 500 + b"\2" * 32 * 300 + b"\3" * 32)
            self.assertEqual(made[2].got, b"")  # no end known: nothing is heard twice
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
        server = await asyncio.start_server(serve, "127.0.0.1", 0, limit=1024)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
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
        cfg["realtime"].update(speak=False)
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
        self.assertIn("conversation.item.create", sent)  # but it knows of it, for what is said next


class Claims(unittest.IsolatedAsyncioTestCase):
    async def test_nothing_done_is_not_done(self):
        for say, looks in (("已删除 Rosella 的邮件", 2), ("Deleted the email", 2), ("第一条是苹果", 1), ("The first one is red", 1)):
            f = RealtimeFront(config.at_providers(json.loads(json.dumps(config.DEFAULTS))), Hands(), lambda m: None)
            f.request, n = "x", []

            async def think(goal, *a, **k):
                n.append(1)
                return [{"type": "done", "say": say if len(n) == 1 else "原本就没有这封邮件"}]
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

    async def test_stop_needs_no_model(self):
        for said, asked in (("停下", 0), ("停一下。", 0), ("停车场在哪", 1)):
            f, n = self.front(said), []

            async def ask():
                n.append(1)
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
        self.assertTrue(said.startswith("这是第0句") and said.endswith("刚刚好。其余的在浮窗里。") and len(said) < 125, said)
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
            self.assertIn("不要再推理了", bodies[-1]["messages"][-1]["content"])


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


class Seed:
    """Behaves as Seeduplex was seen to; `hears` is a sentence of the user and what comes of it."""

    def __init__(self):
        self.got, self.conns, self.said, self.yes, self.live = [], 0, [], [], None

    async def start(self):
        import websockets
        self.server = await websockets.serve(self.serve, "127.0.0.1", 0, process_request=self.gate)
        return f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"

    refuse = None
    drop = False  # ends each session at once

    def gate(self, conn, req):
        if self.refuse:
            return conn.respond(self.refuse, '{"error": {"message": "requested resource not granted"}}')

    async def serve(self, ws):
        self.conns += 1
        first = json.loads(await ws.recv())
        self.got.append(first)
        await ws.send(json.dumps({"type": "session.created", "session": {"id": "s"}}))
        if first["session"]["tools"]:
            self.live = ws
        if self.drop:
            await ws.send(json.dumps({"type": "session.closed"}))
            return
        async for raw in ws:
            e = json.loads(raw)
            self.got.append(e)
            if e["type"] == "speech_text_buffer.commit":
                (self.yes if e["text"] in duplex.YES else self.said).append(e["text"])
                await ws.send(json.dumps({"type": "response.output_audio.delta", "delta": "AAAA"}))
                await ws.send(json.dumps({"type": "response.output_audio.done"}))
            if e["type"] == "session.close":
                await ws.send(json.dumps({"type": "session.closed"}))

    async def hears(self, text, call=None, reply="", wait=0.05):
        a = "conversation.item.input_audio_transcription."
        await self.live.send(json.dumps({"type": a + "started"}))
        for c in dict.fromkeys((text[:2], text)):  # the whole sentence so far each time
            if c:
                await self.live.send(json.dumps({"type": a + "delta", "delta": c}))
                await asyncio.sleep(0.01)
        await self.live.send(json.dumps({"type": a + "completed", "transcript": text}))
        await asyncio.sleep(wait)
        if call or reply:
            await self.live.send(json.dumps({"type": "response.created"}))
        if call:
            await self.live.send(json.dumps({"type": "response.function_call_arguments.done", "items": [
                {"type": "function_call", "call_id": "c1", "name": call[0], "arguments": json.dumps(call[1])}]}))
        if reply:
            await self.live.send(json.dumps({"type": "response.output_audio.delta", "delta": "AAAA"}))
            await self.live.send(json.dumps({"type": "response.output_text.done", "text": reply}))

    def types(self):
        return [e["type"] for e in self.got]


class Duplex(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.s, self.h, self.drives, self.log = Seed(), Hands(), [], []
        url = await self.s.start()
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(config._SEED_LIVE, url=url)
        self.calls = []

        async def call(path, body=None):
            self.calls.append((path, body))
            return {"pid": 7, "apps": ["TextEdit"], "own_pid": 1, "echo_gone": True}
        self.h.call = call
        self.f = captions.front(cfg, self.h, self.log.append)
        self.assertEqual(type(self.f).__name__, "DuplexFront")
        self.kind = "command"

        async def judge(*a):
            return self.kind
        p = mock.patch.object(duplex, "intent", judge)
        p.start()
        self.addCleanup(p.stop)

        async def drive(goal, turn0, first=None):
            self.drives.append((goal, self.f.request))
            await asyncio.sleep(0.4)
            return "好了", True

        async def reach():
            pass
        self.f._drive, self.f._reach = drive, reach
        self.f.start()
        await asyncio.sleep(0.05)

    async def asyncTearDown(self):
        self.f.stop()
        self.s.server.close()

    async def on(self):
        self.f.listen(True)
        for _ in range(100):
            if self.s.live:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)

    async def test_nothing_is_opened_before_it_is_needed(self):
        self.f.submit("写一首诗")
        await asyncio.sleep(0.2)
        self.assertEqual((self.s.conns, len(self.drives)), (0, 1))

    async def test_a_task_is_answered_at_once_and_reports_by_itself(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.15)
        self.assertEqual(self.s.yes, ["好，我来。"])
        out = [e for e in self.s.got if e["type"] == "conversation.item.create"]
        self.assertEqual((out[0]["items"][0]["call_id"], out[0]["items"][0]["role"]), ("c1", "tool"))
        self.assertEqual(self.s.said, [])  # not done yet
        await asyncio.sleep(0.6)
        self.assertEqual((self.drives, self.s.said), ([("写一首诗", "写一首诗")], ["好了"]))
        self.assertIn(("/play", {"pcm": "AAAA"}), self.calls)
        self.assertEqual(self.s.conns, 1)
        self.assertIn("写一首诗 → 好了", [e for e in self.s.got if e["type"] == "session.update"][-1]["session"]["instructions"])

    async def test_a_start_without_words_stops_nothing(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.1)
        await self.s.live.send(json.dumps({"type": "conversation.item.input_audio_transcription.started"}))
        await asyncio.sleep(0.6)
        self.assertEqual((len(self.drives), self.s.said), (1, ["好了"]))

    async def test_the_caption_is_the_sentence(self):
        await self.on()
        with mock.patch.object(self.h, "status") as st:
            await self.s.hears("帮我写一首诗")
        heard = [c.args[1] for c in st.call_args_list if c.args[0] == "listening"]
        self.assertEqual(heard[-1], "帮我写一首诗")

    async def test_what_is_said_to_somebody_else_is_not_done(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.1)
        self.kind = "chat"
        await self.s.hears("老张，合同发我一下", ("do", {"task": "把合同发给老张"}))
        await asyncio.sleep(0.8)
        self.assertEqual([d[1] for d in self.drives], ["写一首诗", "写一首诗"])  # it carries on with the first
        self.assertEqual(len(self.s.yes), 1)

    async def test_the_same_call_once_more_is_not_a_new_task(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await self.s.live.send(json.dumps({"type": "response.function_call_arguments.done", "items": [
            {"call_id": "c2", "name": "do", "arguments": '{"task": "在备忘录里写一首诗"}'}]}))
        await asyncio.sleep(0.7)
        self.assertEqual((len(self.drives), len(self.s.yes), self.s.said), (1, 1, ["好了"]))
        self.assertEqual({e["items"][0].get("call_id") for e in self.s.got if e["type"] == "conversation.item.create"}, {"c1", "c2"})

    async def test_a_task_typed_with_no_session_is_told_in_one_of_its_own(self):
        self.f.submit("写一首诗")
        await asyncio.sleep(0.9)
        self.assertEqual((self.s.conns, self.s.said, self.f.line_ws), (1, ["好了"], None))

    async def test_a_question_in_the_middle_is_answered_and_the_task_goes_on(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.1)
        await self.s.hears("现在几点", reply="八点半")
        await asyncio.sleep(1.4)
        self.assertEqual([d[1] for d in self.drives], ["写一首诗", "写一首诗"])
        self.assertEqual(self.s.said, ["好了"])

    async def test_a_correction_changes_the_task(self):
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.1)
        await self.s.hears("不对，改成写一封信", ("do", {"task": "改成写一封信"}))
        await asyncio.sleep(0.8)
        self.assertEqual(len(self.drives), 2)
        self.assertIn("写一首诗", self.drives[1][1])
        self.assertIn("改成写一封信", self.drives[1][1])
        self.assertEqual(self.s.said, ["好了"])

    async def test_stop_and_nods(self):
        for words, call, left in (("停", None, 1), ("先这样吧", ("stop", {}), 1), ("嗯", None, 2)):
            self.drives.clear()
            await self.on()
            await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
            await asyncio.sleep(0.1)
            await self.s.hears(words, call)
            await asyncio.sleep(0.7)
            self.assertEqual(len(self.drives), left, words)
            self.assertFalse(self.f.task_open, words)

    async def test_talking_over_it_makes_it_silent(self):
        await self.on()
        for _ in range(5):
            self.f.sounds.put_nowait("AAAA")
        self.calls.clear()
        await self.s.hears("等一下，我想问")
        self.assertEqual(self.calls[-1][0], "/quiet")
        self.assertEqual(self.f.sounds.qsize(), 0)

    async def test_sound_keeps_the_pace_and_is_blank_while_it_would_hear_itself(self):
        await self.on()
        self.f.feed(b"\1" * 3200)  # 100 ms at once
        t = time.perf_counter()
        for _ in range(200):
            if self.s.types().count("input_audio_buffer.append") == 5:
                break
            await asyncio.sleep(0.005)
        self.assertGreater(time.perf_counter() - t, 0.06)
        self.f.echo_gone, self.f.sound_until = False, time.perf_counter() + 5
        self.f.feed(b"\1" * 640)
        await asyncio.sleep(0.1)
        self.assertEqual([e["audio"][:4] for e in self.s.got if e["type"] == "input_audio_buffer.append"][-2:], ["AQEB", "AAAA"])

    async def test_refused_is_said_once(self):
        self.s.refuse = 403
        self.f.listen(True)
        await asyncio.sleep(0.3)
        self.assertEqual(self.h.states.count("error"), 1)
        self.assertIn(("/listen", {"on": False}), self.calls)

    async def test_the_session_ends_when_it_is_not_needed(self):
        self.f.KEEP_S = 0.1
        await self.on()
        self.f.listen(False)
        await asyncio.sleep(1.4)
        self.assertIn("session.close", self.s.types())
        self.assertIsNone(self.f.line_ws)

    async def test_push_to_talk(self):
        loud = b"\1\x10" * 320
        for wait in (0.2, 0):  # connected already, and released before it is
            self.f.hold(True)
            await asyncio.sleep(wait)
            self.f.feed(loud * 5)
            self.f.hold(False)
            await asyncio.sleep(0.4)
            sound = [t for t in self.s.types() if t.startswith("input_audio")]
            self.assertEqual(sound[-7:], ["input_audio_buffer.append"] * 5 + ["input_audio_buffer.commit", "input_audio_mute.commit"])
            self.s.got.clear()
            if wait:
                await self.f.line_ws.close()
                await asyncio.sleep(0.1)
                self.assertIsNone(self.f.line_ws)
                self.assertEqual(self.s.conns, 1)  # nobody talks: no new one

    async def test_a_tap_leaves_no_session_open(self):
        self.f.hold(True)
        self.f.feed(b"\1\x10" * 640)
        self.f.hold(False, cancelled=True)
        await asyncio.sleep(1.4)
        self.assertIsNone(self.f.line_ws)
        self.assertNotIn("input_audio_buffer.append", self.s.types())

    async def test_catching_up_leaves_out_the_pauses(self):
        await self.on()
        self.f.feed(bytes(640 * 40) + b"\1\x10" * 320 * 5)
        await asyncio.sleep(0.5)
        self.assertLess(self.s.types().count("input_audio_buffer.append"), 20)
        self.assertEqual(sum(e["type"] == "input_audio_buffer.append" and e["audio"].startswith("ARAB") for e in self.s.got), 5)

    async def test_sessions_that_end_at_once_are_not_opened_one_after_the_other(self):
        self.s.drop = True
        self.f.listen(True)
        await asyncio.sleep(1)
        self.assertEqual(self.s.conns, 1)

    async def test_a_call_before_the_sentence_is_final(self):
        await self.on()
        a = "conversation.item.input_audio_transcription."

        async def send(**e):
            await self.s.live.send(json.dumps(e))
        for final in ("写一首诗", "写一首诗，要短"):
            self.drives.clear()
            await send(type=a + "started")
            await send(type=a + "delta", delta="写一首")
            await send(type="response.function_call_arguments.done", items=[
                {"call_id": "c", "name": "do", "arguments": '{"task": "写一首诗"}'}])
            await asyncio.sleep(0.05)
            await send(type=a + "delta", delta="写一首诗")
            await send(type=a + "completed", transcript=final)
            await asyncio.sleep(1.2)
            self.assertEqual([d[1] for d in self.drives], ["写一首诗"])
            self.assertFalse(self.f.task_open)

    async def test_an_old_answer_is_not_given_again(self):
        self.f.ANSWER_S = 0.2
        await self.on()
        await self.s.hears("现在几点", reply="八点半")
        await asyncio.sleep(0.8)
        await self.s.hears("你晚上吃什么")  # to somebody else
        await asyncio.sleep(0.5)
        self.assertEqual([p["result"] for p in self.f.past], ["八点半"])
        self.assertEqual(self.h.states.count("done"), 1)

    async def test_typing_after_talking(self):
        self.f.ANSWER_S = 0.3
        await self.on()
        await self.s.hears("你晚上吃什么")
        self.f.submit("写一首诗")
        await asyncio.sleep(1)
        self.assertEqual((len(self.drives), self.s.said), (1, ["好了"]))
        self.assertEqual(self.h.states[-1], "done")

    async def test_stop_pressed_before_the_call_arrives(self):
        await self.on()
        await self.s.hears("写一首诗")
        self.f.halt()
        await self.s.live.send(json.dumps({"type": "response.function_call_arguments.done", "items": [
            {"call_id": "c", "name": "do", "arguments": '{"task": "写一首诗"}'}]}))
        await asyncio.sleep(0.2)
        self.assertEqual(self.drives, [])

    async def test_its_own_voice_is_no_request(self):
        self.f.ANSWER_S = 0.2
        await self.on()
        await self.s.hears("写一首诗", ("do", {"task": "写一首诗"}))
        await asyncio.sleep(0.1)
        self.f.spoken, self.f.sound_until = "好的，我这就写，马上停下来看看", time.perf_counter() + 1
        await self.s.hears("停下")
        await asyncio.sleep(1)
        self.assertEqual(len(self.drives), 2)  # carried on


class Turns(unittest.IsolatedAsyncioTestCase):
    """The front without a realtime model: who gets to interrupt, stop and start."""

    async def asyncSetUp(self):
        cfg = config.at_providers(json.loads(json.dumps(config.DEFAULTS)))
        cfg["realtime"].update(model="", speak=False, stream=False, head_start=False)
        self.said, self.kind, self.drives, self.log = "", "command", [], []
        self.f = captions.front(cfg, Hands(), self.log.append, caption=lambda: self.said)
        self.assertIsInstance(self.f, captions.CaptionFront)

        async def judge(*a):
            return self.kind

        async def drive(goal, turn0, first=None):
            self.drives.append(goal)
            await asyncio.sleep(0.3)
            return "好了", True
        self.f._drive = drive

        async def reach():
            pass
        self.f._reach = reach
        p = mock.patch.object(captions, "intent", judge)
        p.start()
        self.addCleanup(p.stop)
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
        await self.say("写一首诗", wait=0.6)
        self.assertEqual(self.drives, ["写一首诗"])
        self.assertEqual(self.f.past[-1]["result"], "好了")

    async def test_chat_is_ignored(self):
        await self.say("今天好累", "chat", 0.3)
        self.assertEqual((self.drives, self.f.task_open), ([], False))

    async def test_task_survives_chat_and_nods(self):
        for words, kind in (("我在跟别人说话", "chat"), ("嗯", "command")):
            self.drives.clear()
            await self.say("写一首诗")
            await self.say(words, kind, 0.7)
            self.assertEqual(self.drives, ["写一首诗", "写一首诗"], words)
            self.assertEqual(self.f.past[-1]["request"], "写一首诗")

    async def test_correction_knows_the_task(self):
        await self.say("写一首诗")
        await self.say("不对，改成写一封信", wait=0.6)
        self.assertEqual(len(self.drives), 2)
        self.assertIn("写一首诗", self.drives[1])
        self.assertIn("改成写一封信", self.drives[1])

    async def test_stop(self):
        for words, kind in (("停", "command"), ("先这样吧别弄了", "stop")):
            self.f.past.clear()
            await self.say("写一首诗")
            await self.say(words, kind, 0.6)
            self.assertEqual((self.f.task_open, self.f.past, self.f.set_aside), (False, [], None), words)

    async def test_stop_that_the_final_text_misheard(self):
        for partial, final, stops in (("停下", "听下。", True), ("停", "停车场在哪", False), ("打开", "打开", False)):
            self.f.past.clear()
            self.drives.clear()
            await self.say("写一首诗")
            self.f.partial(partial)
            self.said = final
            self.f.heard(final)
            await asyncio.sleep(0.6)
            self.assertEqual(len(self.drives), 1 if stops else 2, final)

    async def test_sentence_that_never_ends(self):
        self.f.QUIET_S = 0.1
        await self.say("写一首诗")
        self.f.partial("那个")
        await asyncio.sleep(0.8)
        self.assertEqual(self.drives, ["写一首诗", "写一首诗"])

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
