"""OpenAI-compatible chat completions, returning one JSON object."""

from __future__ import annotations

import asyncio
import json
import re
import time

import httpx

from . import config


class LLM:
    def __init__(self, spec: dict):
        self.spec = spec
        self.key = config.secret(spec["key"])
        self.http = httpx.AsyncClient(timeout=60, trust_env=False)
        self.last_ms = 0.0
        self.last_usage: dict = {}
        self.last_note = ""  # what went wrong on the way to the last answer, if anything

    async def json(self, messages: list[dict], max_tokens: int = 1200) -> dict:
        t0 = time.perf_counter()
        body = {"model": self.spec["model"], "messages": messages, "max_tokens": max_tokens, **self.spec.get("extra", {})}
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


    async def act(self, system: str, text: str, image: str | None, max_tokens: int = 1500,
                  effort: str | None = None, late_s: float = 7, before: str | None = None) -> dict:
        """One JSON object from the Responses API, streamed: it answers a
        screenshot about a second sooner than chat completions do. The service
        is now and then several times slower than usual: when nothing has come
        after `late_s`, ask a second time and take whichever answers first.
        `before` is an earlier picture, shown ahead of the current one."""
        images = [x for x in (before, image) if x]
        t0 = time.perf_counter()
        content: list[dict] = [{"type": "input_text", "text": text}]
        content += [{"type": "input_image", "image_url": "data:image/jpeg;base64," + x} for x in images]
        effort = effort or (self.spec.get("extra") or {}).get("reasoning_effort", "low")
        body = {"model": self.spec["model"], "stream": True, "max_output_tokens": max_tokens, "reasoning": {"effort": effort},
                "instructions": system, "input": [{"role": "user", "content": content}]}
        if self.spec.get("api") == "chat":
            body = {"model": self.spec["model"], "stream": True, "max_tokens": max_tokens, "stream_options": {"include_usage": True},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": [
                        {"type": "text", "text": text}, *[{"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64," + x}} for x in images]]}], **self.spec.get("extra", {})}
        errs: list[str] = []
        self.last_note = ""
        started = asyncio.Event()  # the first words of an answer: no need for a second try
        tries = {asyncio.create_task(self._stream(body, started))}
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
                    tries.add(asyncio.create_task(self._stream(body, started)))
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
                if not tries and sent < 4:
                    await asyncio.sleep(1.5 * (sent - 1) if sent > 1 else 0.5)
                    sent += 1
                    tries.add(asyncio.create_task(self._stream(body, started)))
            raise RuntimeError(f"{self.spec['model']}: {errs[-1] if errs else 'no answer'}")
        finally:
            for t in (*tries, first_words):
                t.cancel()

    async def _stream(self, body: dict, started: asyncio.Event) -> tuple[dict | None, dict, str, bool]:
        """One try: (the object, token usage, what went wrong, no use trying again)."""
        out, err, usage = "", "", {}
        try:
            async with self.http.stream("POST", self.spec["base_url"].rstrip("/")
                                        + ("/chat/completions" if "messages" in body else "/responses"), json=body, timeout=25,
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


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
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
        return next((o for o in reversed(found) if o.get("actions")), found[-1])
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
    return None
