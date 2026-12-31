"""OpenAI-compatible chat completions, returning one JSON object."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import sys
import time

import httpx

from . import config


THINK_S = 20  # a model told to think by its own switch gets this long for one answer
TOO_LONG = f"still thinking after {THINK_S} s"
RAMBLING = 800  # characters: this long without an action is no answer any more


def _on_its_way(sock) -> int:
    """Bytes handed to macOS for sending that the other side has not got yet: a
    screenshot fits into that buffer, and seems sent long before it is."""
    try:
        return sock.getsockopt(socket.SOL_SOCKET, 0x1024) if sys.platform == "darwin" else 0  # SO_NWRITE
    except OSError:  # closed
        return 0


class LLM:
    def __init__(self, spec: dict):
        self.spec = spec
        self.key = config.secret(spec["key"])
        self.http = httpx.AsyncClient(timeout=60, trust_env=False)
        self.last_ms = 0.0
        self.last_usage: dict = {}
        self.last_note = ""  # what went wrong on the way to the last answer, if anything
        self.unsent: dict[object, float] = {}  # requests not sent off yet, and since when
        self.t_ask = 0.0
        self.socks: list = []

    def stuck(self) -> bool:
        """Connecting or sending takes long: that is the network, not the model."""
        now = time.perf_counter()
        return any(now - t > 2 for t in self.unsent.values()) or now - self.t_ask > 2 and any(map(_on_its_way, self.socks))

    async def json(self, messages: list[dict], max_tokens: int = 1200) -> dict:
        t0 = time.perf_counter()
        # OpenAI's own service refuses max_tokens for models that reason, and counts the reasoning.
        limit = {"max_completion_tokens": max_tokens + 1000} if self.spec["model"].startswith("gpt-") else {"max_tokens": max_tokens}
        body = {"model": self.spec["model"], "messages": messages, **limit, **self.spec.get("extra", {})}
        last_err = ""
        for _ in range(2):  # one retry for an empty or unreadable reply
            r = await self.http.post(self.spec["base_url"].rstrip("/") + "/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {self.key}"})
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code < 500:
                    break
                continue
            data = r.json()
            self.last_usage = data.get("usage") or {}
            choices = data.get("choices") or []
            if not choices:  # the gateway sometimes answers 200 with no choices
                last_err = f"empty reply: {str(data)[:160]}"
                continue
            text = (choices[0].get("message", {}).get("content") or "").strip()
            obj = parse_json(text)
            if obj is not None:
                self.last_ms = (time.perf_counter() - t0) * 1000
                return obj
            last_err = f"no JSON in reply: {text[:160]!r}"
        self.last_ms = (time.perf_counter() - t0) * 1000
        raise RuntimeError(f"{self.spec['model']}: {last_err}")


    async def quick_vision(self, prompt: str, image_b64: str, *, max_tokens: int = 80, timeout: float = 4.5) -> str:
        """Sub-second single-turn multimodal query returning plain text (used by 60Hz controller semantic eye)."""
        model = self.spec["model"]
        use_resp = model.startswith("gpt-") and self.spec.get("api") != "chat"
        base = self.spec["base_url"].rstrip("/")
        if use_resp:
            url = base + "/responses"
            effort = (self.spec.get("extra") or {}).get("reasoning_effort", "low")
            min_out = 128 if effort == "none" else 256
            body = {
                "model": model,
                "max_output_tokens": max(min_out, max_tokens + (64 if effort == "none" else 192)),
                "reasoning": {"effort": effort},
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": "data:image/jpeg;base64," + image_b64},
                    ],
                }],
            }
        else:
            url = base + "/chat/completions"
            extra = {k: v for k, v in (self.spec.get("extra") or {}).items()}
            body = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                    ],
                }],
                **extra,
            }
        r = await self.http.post(url, json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"{model}: HTTP {r.status_code}: {r.text[:140]}")
        data = r.json()
        if use_resp:
            parts = []
            for o in data.get("output") or []:
                for c in o.get("content") or []:
                    if c.get("text"):
                        parts.append(str(c["text"]))
            return "".join(parts).strip()
        choices = data.get("choices") or []
        return ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""

    async def act(self, system: str, text: str, image: str | None, max_tokens: int = 1500,
                  effort: str | None = None, late_s: float = 7, before: str | None = None,
                  extra_images: list[str] | None = None) -> dict:
        """One JSON object from the Responses API, streamed: it answers a
        screenshot about a second sooner than chat completions do. The service
        is now and then several times slower than usual: when nothing has come
        after `late_s`, ask a second time and take whichever answers first.
        `before` is an earlier picture, shown ahead of the current one.
        `extra_images` appends additional pictures (close-up zoom, audio-onset
        frames, or recalled historical keyframes) after the current one."""
        images = [x for x in (before, image, *(extra_images or ())) if x]
        t0 = time.perf_counter()
        content: list[dict] = [{"type": "input_text", "text": text}]
        content += [{"type": "input_image", "image_url": "data:image/jpeg;base64," + x} for x in images]
        harder = self.spec.get("think_extra", {}) if effort else {}  # how a chat model is told to think more
        effort = effort or (self.spec.get("extra") or {}).get("reasoning_effort", "low")
        body = {"model": self.spec["model"], "stream": True, "max_output_tokens": max_tokens, "reasoning": {"effort": effort},
                "instructions": system, "input": [{"role": "user", "content": content}]}
        if self.spec.get("api") == "chat":
            body = {"model": self.spec["model"], "stream": True, "max_tokens": max_tokens, "stream_options": {"include_usage": True},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": [
                        {"type": "text", "text": text}, *[{"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64," + x}} for x in images]]}], **self.spec.get("extra", {}), **harder}
        errs: list[str] = []
        self.last_note = ""
        self.unsent.clear()
        self.t_ask = t0
        plain = {k: v for k, v in body.items() if k not in harder} | {k: v for k, v in (self.spec.get("extra") or {}).items() if k in harder}
        started = asyncio.Event()  # the first words of an answer: no need for a second try
        tries = {asyncio.create_task(self._bounded(body, started))}
        sent, second = 1, False
        first_words = asyncio.create_task(started.wait())
        try:
            while tries:
                wait = max(0.0, late_s - (time.perf_counter() - t0)) if not second and not started.is_set() else None
                done, _ = await asyncio.wait(tries | (set() if started.is_set() else {first_words}), timeout=wait,
                                             return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    second = True
                    sent += 1
                    errs.append(f"nothing after {late_s:.0f} s, asked again")
                    tries.add(asyncio.create_task(self._bounded(body, started)))
                    continue
                for t in done & tries:
                    tries.discard(t)
                    obj, usage, err, fatal = t.result()
                    if obj is not None:
                        self.last_usage, self.last_note = usage, "; ".join(errs)
                        self.last_ms = (time.perf_counter() - t0) * 1000
                        return obj
                    errs.append(f"{err[:200]} after {(time.perf_counter() - t0) * 1000:.0f} ms")
                    if fatal:
                        raise RuntimeError(f"{self.spec['model']}: {err}")
                    if err.startswith(("thinks aloud", "no JSON")) and self.spec.get("think_extra"):
                        # It has something to work out: let it, where that belongs.
                        body = {**plain, **self.spec["think_extra"], "max_tokens": max(max_tokens, 6000)}
                    elif err.startswith("cut off: max_output_tokens"):
                        if "max_output_tokens" in body:
                            body = {**body, "max_output_tokens": max(int(body["max_output_tokens"]), 4096)}
                        elif "max_tokens" in body:
                            body = {**body, "max_tokens": max(int(body["max_tokens"]), 4096)}
                    elif err.startswith(("thinks aloud", "no JSON")):
                        nudge = "\n\nIMPORTANT: Your previous attempt was not valid JSON. Reply ONLY with a single raw JSON object {\"actions\": [...]}. Do not write prose, XML/DSML tags, or markdown."
                        if "input" in body and body["input"]:
                            inp = [dict(body["input"][0])]
                            c0 = list(inp[0].get("content") or [])
                            if c0 and c0[0].get("type") == "input_text" and "Reply ONLY with a single raw JSON" not in c0[0].get("text", ""):
                                c0[0] = {**c0[0], "text": c0[0]["text"] + nudge}
                                inp[0]["content"] = c0
                                body = {**body, "input": inp}
                        elif "messages" in body:
                            body = {**plain, "messages": [*plain["messages"], {"role": "user", "content": nudge.strip()}]}
                    elif err == TOO_LONG:  # enough of that
                        body = {**plain, "messages": [*plain["messages"], {"role": "user", "content": "不要再推理了，现在就只回复 JSON，给出最有把握的下一步。"}]}
                if not tries and sent < 4:
                    await asyncio.sleep(1.5 * (sent - 1) if sent > 1 else 0.5)
                    sent += 1
                    tries.add(asyncio.create_task(self._bounded(body, started)))
            raise RuntimeError(f"{self.spec['model']}: {errs[-1] if errs else 'no answer'}")
        finally:
            for t in (*tries, first_words):
                t.cancel()

    async def _bounded(self, body: dict, started: asyncio.Event) -> tuple[dict | None, dict, str, bool]:
        think = self.spec.get("think_extra")
        if not think or any(body.get(k) != v for k, v in think.items()):
            return await self._stream(body, started)
        try:
            return await asyncio.wait_for(self._stream(body, started), THINK_S)
        except (TimeoutError, asyncio.TimeoutError):
            return None, {}, TOO_LONG, False

    async def _stream(self, body: dict, started: asyncio.Event) -> tuple[dict | None, dict, str, bool]:
        """One try: (the object, token usage, what went wrong, no use trying again)."""
        out, err, usage = "", "", {}
        self.unsent[object()] = time.perf_counter()

        async def trace(event: str, info: dict) -> None:
            if event == "connection.connect_tcp.complete":
                self.socks = [s for s in self.socks if s.fileno() >= 0] + [info["return_value"].get_extra_info("socket")]
            if event.endswith("send_request_body.complete"):
                self.unsent.clear()  # (a try that failed to connect counts until one goes through)
        try:
            async with self.http.stream("POST", self.spec["base_url"].rstrip("/")
                                        + ("/chat/completions" if "messages" in body else "/responses"), json=body, timeout=25, extensions={"trace": trace},
                                        headers={"Authorization": f"Bearer {self.key}"}) as r:
                if r.status_code != 200:
                    return None, {}, f"HTTP {r.status_code}: {(await r.aread())[:200]!r}", r.status_code in (400, 401, 403, 404)
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    e = json.loads(line[6:])
                    kind = e.get("type")
                    if "messages" in body:
                        usage = e.get("usage") or usage
                        piece = ((e.get("choices") or [{}])[0].get("delta") or {}).get("content")
                        if piece:
                            out += piece
                            started.set()
                            if len(out) > RAMBLING and '"actions"' not in out:
                                return None, usage, "thinks aloud instead of answering", False
                        continue
                    if kind == "response.output_text.delta":
                        out += e.get("delta") or ""
                        started.set()
                    elif kind in ("response.completed", "response.incomplete"):
                        usage = (e.get("response") or {}).get("usage") or {}
                        if kind == "response.incomplete":
                            err = "cut off: " + str((e["response"].get("incomplete_details") or {}).get("reason"))
                    elif kind in ("response.failed", "error"):
                        err = json.dumps(e.get("response", {}).get("error") or e)[:200]
        except httpx.HTTPError as exc:
            return None, usage, f"{type(exc).__name__}: {exc}", False
        except ValueError as exc:
            return None, usage, f"unreadable reply: {exc}", False
        obj = parse_json(out)
        return obj, usage, err or f"no JSON in reply: …{out[-160:]!r}", False


def _parse_dsml(text: str) -> dict | None:
    """Fallback for DeepSeek XML/DSML tool-call blocks emitted instead of JSON."""
    if "DSML" not in text or "invoke" not in text:
        return None
    acts: list[dict[str, object]] = []
    extra: dict[str, object] = {}
    for inv in re.finditer(r'invoke\s+name="([^"]+)"[^>]*>(.*?)</[^>]*invoke>', text, re.S):
        act: dict[str, object] = {"type": inv.group(1).strip()}
        for pm in re.finditer(
            r'parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?[^>]*>(.*?)</[^>]*parameter>',
            inv.group(2),
            re.S,
        ):
            k, is_str, raw_v = pm.group(1).strip(), pm.group(2), pm.group(3)
            if is_str == "true":
                act[k] = raw_v
            else:
                stripped = raw_v.strip()
                if is_str == "false" or (k != "text" and stripped.startswith(("[", "{"))):
                    try:
                        act[k] = json.loads(stripped)
                    except ValueError:
                        act[k] = stripped
                else:
                    act[k] = stripped
        if isinstance(act.get("actions"), list) and all(isinstance(x, dict) for x in act["actions"]):
            acts.extend(act["actions"])
            for k, v in act.items():
                if k not in ("type", "actions"):
                    extra[k] = v
        else:
            acts.append(act)
    if not acts:
        return None
    return {**extra, "actions": acts}


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(text, strict=False)  # (a line break inside a string is no reason to ask again)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    # When a non-JSON reply wraps tool calls in DeepSeek DSML blocks, read them
    # before scanning for inner braces so typed JSON text or an `actions` list
    # parameter is not mistaken for the whole reply.
    if not text.startswith("{") and (dsml := _parse_dsml(text)):
        return dsml
    # Sometimes the answer comes twice in a row, the second thought last.
    found, at = [], text.find("{")
    while at >= 0:
        try:
            obj, end = json.JSONDecoder().raw_decode(text, at)
        except ValueError:
            break
        if isinstance(obj, dict):
            found.append(obj)
        at = text.find("{", end)
    if found:
        # Take the FIRST non-empty action plan so a multi-turn self-simulation
        # ending in a premature {"type": "done"} never skips step 1.
        return next((o for o in found if o.get("actions")), found[-1])
    # A note to itself with quotation marks in it, or one action written wrongly,
    # spoils the whole: the actions up to the first unreadable one still hold.
    if text.startswith("{") and (m := re.search(r'"actions"\s*:\s*\[', text)):
        acts, at = [], m.end()
        while (m := re.compile(r"[\s,]*(?=\{)").match(text, at)):
            try:
                obj, at = json.JSONDecoder(strict=False).raw_decode(text, m.end())
            except ValueError:
                break
            acts.append(obj)
        if acts:
            return {"actions": acts}
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except ValueError:
            pass
    # A bracket or two missing at the very end is all that keeps some replies
    # from being read; asking again would take seconds.
    for tail in ("}", "]}", "}]}"):
        try:
            obj = json.loads(text + tail)
            return obj if isinstance(obj, dict) else None
        except ValueError:
            continue
    return _parse_dsml(text)
