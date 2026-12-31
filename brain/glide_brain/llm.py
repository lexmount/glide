"""OpenAI-compatible streaming chat & responses client returning structured JSON."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import time

import httpx

from . import config
from .text_utils import strip_code_fences

THINK_S = 9
TOO_LONG = f"still thinking after {THINK_S} s"
RAMBLING = 800


def _on_its_way(sock) -> int:
    """Unsent bytes still buffered in macOS kernel socket send buffer."""
    try:
        return sock.getsockopt(socket.SOL_SOCKET, 0x1024) if sys.platform == "darwin" else 0
    except OSError:
        return 0


def _uses_responses_api(spec: dict) -> bool:
    api = str(spec.get("api") or "").lower().strip()
    if api == "chat":
        return False
    if api == "responses":
        return True
    return str(spec.get("model") or "").startswith("gpt-")


class LLM:
    def __init__(self, spec: dict):
        self.spec = spec
        self.key = config.secret(spec["key"])
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(45.0, connect=10.0),
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=60.0),
        )
        self.last_ms = 0.0
        self.last_usage: dict = {}
        self.last_note = ""
        self.unsent: dict[object, float] = {}
        self.t_ask = 0.0
        self.socks: list = []

    def stuck(self) -> bool:
        now = time.perf_counter()
        return any(now - t > 2 for t in self.unsent.values()) or now - self.t_ask > 2 and any(map(_on_its_way, self.socks))

    async def json(self, messages: list[dict], max_tokens: int = 1200) -> dict:
        t0 = time.perf_counter()
        extra = dict(self.spec.get("extra") or {})
        eff = str(extra.get("reasoning_effort") or "none").lower()
        needs_headroom = self.spec["model"].startswith("gpt-") or eff not in ("", "none", "disabled")
        if self.spec["model"].startswith("gpt-"):
            limit = {"max_completion_tokens": max_tokens + 1000}
        else:
            min_r = 2200 if eff == "high" else 1600
            limit = {"max_tokens": max(max_tokens, min_r) if needs_headroom else max_tokens}
        body = {"model": self.spec["model"], "messages": messages, **limit, **extra}
        auto_rf = bool(self.spec.get("json_mode", True) and "response_format" not in body)
        if auto_rf:
            body["response_format"] = {"type": "json_object"}
        last_err = ""
        stripped_rf = False
        for _ in range(3):
            r = await self.http.post(
                self.spec["base_url"].rstrip("/") + "/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.key}"},
            )
            if r.status_code == 400 and auto_rf and not stripped_rf and "response_format" in body:
                stripped_rf = True
                body = {k: v for k, v in body.items() if k != "response_format"}
                continue
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code < 500:
                    break
                continue
            data = r.json()
            self.last_usage = data.get("usage") or {}
            choices = data.get("choices") or []
            if not choices:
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
        """Sub-second single-turn multimodal query returning plain text."""
        model = self.spec["model"]
        use_resp = _uses_responses_api(self.spec)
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
            extra = dict(self.spec.get("extra") or {})
            eff = str(extra.get("reasoning_effort") or "none").lower()
            budget = max(max_tokens, 600) if eff not in ("", "none", "disabled") else max_tokens
            body = {
                "model": model,
                "max_tokens": budget,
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

    async def act(
        self,
        system: str,
        text: str,
        image: str | None,
        max_tokens: int = 1500,
        effort: str | None = None,
        late_s: float = 5.5,
        before: str | None = None,
        extra_images: list[str] | None = None,
    ) -> dict:
        """Stream one JSON action plan with hedged retry on slow tail latency."""
        images = [x for x in (before, image, *(extra_images or ())) if x]
        t0 = time.perf_counter()
        use_resp = _uses_responses_api(self.spec)
        harder = dict(self.spec.get("think_extra") or {}) if effort else {}
        if effort and "reasoning_effort" in (self.spec.get("extra") or {}):
            harder["reasoning_effort"] = effort
        elif effort and not harder:
            harder["reasoning_effort"] = effort
        eff = effort or (self.spec.get("extra") or {}).get("reasoning_effort", "low")
        auto_rf = False
        if use_resp:
            content: list[dict] = [{"type": "input_text", "text": text}]
            content += [{"type": "input_image", "image_url": "data:image/jpeg;base64," + x} for x in images]
            body: dict = {
                "model": self.spec["model"],
                "stream": True,
                "max_output_tokens": max_tokens,
                "reasoning": {"effort": eff},
                "instructions": system,
                "input": [{"role": "user", "content": content}],
            }
        else:
            extra = dict(self.spec.get("extra") or {})
            eff_chat = str(harder.get("reasoning_effort") or extra.get("reasoning_effort") or "none").lower()
            chat_budget = max(max_tokens, 2600) if eff_chat not in ("", "none", "disabled") else max_tokens
            body = {
                "model": self.spec["model"],
                "stream": True,
                "max_tokens": chat_budget,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                            *[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + x}} for x in images],
                        ],
                    },
                ],
                **extra,
                **harder,
            }
            auto_rf = bool(self.spec.get("json_mode", True) and "response_format" not in body)
            if auto_rf:
                body["response_format"] = {"type": "json_object"}
        errs: list[str] = []
        self.last_note = ""
        self.unsent.clear()
        self.t_ask = t0
        plain = {k: v for k, v in body.items() if k not in harder} | {
            k: v for k, v in (self.spec.get("extra") or {}).items() if k in harder
        }
        started = asyncio.Event()
        tries = {asyncio.create_task(self._bounded(body, started))}
        sent, second, stripped_rf = 1, False, False
        first_words = asyncio.create_task(started.wait())
        try:
            while tries:
                wait = max(0.0, late_s - (time.perf_counter() - t0)) if not second and not started.is_set() else None
                done, _ = await asyncio.wait(
                    tries | (set() if started.is_set() else {first_words}),
                    timeout=wait,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    second = True
                    sent += 1
                    errs.append(f"nothing after {late_s:.1f} s, asked again")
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
                        if "HTTP 400" in err and auto_rf and not stripped_rf and "response_format" in body:
                            stripped_rf = True
                            body = {k: v for k, v in body.items() if k != "response_format"}
                            plain = {k: v for k, v in plain.items() if k != "response_format"}
                            # Cancel any sibling hedged 400 request and immediately retry once without response_format.
                            for sib in list(tries):
                                sib.cancel()
                            tries.clear()
                            sent += 1
                            tries.add(asyncio.create_task(self._bounded(body, started)))
                            break
                        raise RuntimeError(f"{self.spec['model']}: {err}")
                    if err.startswith(("thinks aloud", "no JSON")):
                        nudge = '\n\nIMPORTANT: Reply ONLY with a single raw JSON object {"actions": [...]}. No XML, DSML, prose, or markdown.'
                        if "input" in body and body["input"]:
                            inp = [dict(body["input"][0])]
                            c0 = list(inp[0].get("content") or [])
                            if c0 and c0[0].get("type") == "input_text" and "Reply ONLY with a single raw JSON" not in c0[0].get("text", ""):
                                c0[0] = {**c0[0], "text": c0[0]["text"] + nudge}
                                inp[0]["content"] = c0
                                body = {**body, "input": inp}
                        elif "messages" in body:
                            base_body = (
                                {**plain, **self.spec["think_extra"], "max_tokens": max(max_tokens, 6000)}
                                if self.spec.get("think_extra") and not err.startswith("no JSON")
                                else dict(plain)
                            )
                            body = {**base_body, "messages": [*plain["messages"], {"role": "user", "content": nudge.strip()}]}
                    elif err == TOO_LONG:
                        fast_plain = dict(plain)
                        if "reasoning_effort" in fast_plain or "reasoning_effort" in (self.spec.get("extra") or {}):
                            fast_plain["reasoning_effort"] = "none"
                        body = {
                            **fast_plain,
                            "messages": [*plain["messages"], {"role": "user", "content": "Stop reasoning and reply now with ONLY the JSON action plan."}],
                        }
                if not tries and sent < 4:
                    await asyncio.sleep(1.0 * (sent - 1) if sent > 1 else 0.35)
                    sent += 1
                    tries.add(asyncio.create_task(self._bounded(body, started)))
            raise RuntimeError(f"{self.spec['model']}: {errs[-1] if errs else 'no answer'}")
        finally:
            for t in (*tries, first_words):
                t.cancel()
            if tries or first_words:
                await asyncio.gather(*tries, first_words, return_exceptions=True)

    async def warm(self) -> None:
        """Establish a warm TLS/HTTP keep-alive connection to the gateway so first-turn latency has 0 ms handshake overhead."""
        base = (self.spec.get("base_url") or "").rstrip("/")
        if not base or not self.key:
            return
        try:
            await self.http.get(base + "/models", timeout=3.0, headers={"Authorization": f"Bearer {self.key}"})
        except Exception:
            pass

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _bounded(self, body: dict, started: asyncio.Event) -> tuple[dict | None, dict, str, bool]:
        think = self.spec.get("think_extra")
        if not think or any(body.get(k) != v for k, v in think.items()):
            return await self._stream(body, started)
        try:
            return await asyncio.wait_for(self._stream(body, started), THINK_S)
        except (TimeoutError, asyncio.TimeoutError):
            return None, {}, TOO_LONG, False

    async def _stream(self, body: dict, started: asyncio.Event) -> tuple[dict | None, dict, str, bool]:
        out, err, usage = "", "", {}
        t_stream = time.perf_counter()
        self.unsent[object()] = t_stream

        async def trace(event: str, info: dict) -> None:
            if event == "connection.connect_tcp.complete":
                self.socks = [s for s in self.socks if s.fileno() >= 0] + [info["return_value"].get_extra_info("socket")]
            if event.endswith("send_request_body.complete"):
                self.unsent.clear()

        try:
            async with self.http.stream(
                "POST",
                self.spec["base_url"].rstrip("/") + ("/chat/completions" if "messages" in body else "/responses"),
                json=body,
                timeout=25,
                extensions={"trace": trace},
                headers={"Authorization": f"Bearer {self.key}"},
            ) as r:
                if r.status_code != 200:
                    return None, {}, f"HTTP {r.status_code}: {(await r.aread())[:200]!r}", r.status_code in (400, 401, 403, 404)
                async for line in r.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    e = json.loads(line[6:])
                    kind = e.get("type")
                    if "messages" in body:
                        usage = e.get("usage") or usage
                        delta = (e.get("choices") or [{}])[0].get("delta") or {}
                        if delta.get("reasoning_content"):
                            started.set()
                            if not out.strip() and (time.perf_counter() - t_stream) > THINK_S:
                                return None, usage, TOO_LONG, False
                        piece = delta.get("content")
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


def _extract_actions_array(text: str) -> list[dict]:
    """Recover valid JSON action objects from a partially malformed `{"actions": [...]}` payload."""
    idx = text.find('"actions"')
    if idx < 0:
        return []
    bracket = text.find("[", idx + len('"actions"'))
    if bracket < 0:
        return []
    decoder = json.JSONDecoder(strict=False)
    acts: list[dict] = []
    pos = bracket + 1
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or text[pos] != "{":
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        if isinstance(obj, dict):
            acts.append(obj)
    return acts


def parse_json(text: str) -> dict | None:
    """Structural JSON object parser with recovery for minor truncation or prose wrapping (zero regex)."""
    cleaned = strip_code_fences(text)
    if not cleaned:
        return None
    try:
        obj = json.loads(cleaned, strict=False)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass

    decoder = json.JSONDecoder(strict=False)
    found: list[dict] = []
    at = cleaned.find("{")
    while at >= 0:
        try:
            obj, end = decoder.raw_decode(cleaned, at)
        except ValueError:
            break
        if isinstance(obj, dict):
            found.append(obj)
        at = cleaned.find("{", end)
    if found:
        return next((o for o in found if o.get("actions")), found[-1])

    if cleaned.startswith("{"):
        acts = _extract_actions_array(cleaned)
        if acts:
            return {"actions": acts}

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1], strict=False)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    for tail in ("}", "]}", "}]}"):
        try:
            obj = json.loads(cleaned + tail, strict=False)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue

    dsml_acts = _extract_dsml_actions(cleaned)
    if dsml_acts:
        return {"actions": dsml_acts}
    return None


def _extract_dsml_actions(text: str) -> list[dict]:
    """Recover actions ONLY from authentic `<|DSML| invoke>` markup blocks (never plain prose; zero regex)."""
    tag = "<\uff5cDSML\uff5c"
    inv_open = tag + " invoke name=\""
    inv_close = "</\uff5cDSML\uff5c invoke>"
    param_open = tag + " parameter name=\""
    param_close = "</\uff5cDSML\uff5c parameter>"
    if tag not in text or inv_open not in text or inv_close not in text:
        return []
    acts: list[dict] = []
    pos = 0
    while True:
        inv = text.find(inv_open, pos)
        if inv < 0:
            break
        name_start = inv + len(inv_open)
        name_end = text.find("\"", name_start)
        if name_end < 0:
            break
        name = text[name_start:name_end].strip()
        close = text.find(inv_close, name_end)
        if close < 0:
            break
        block = text[name_end:close]
        act: dict = {"type": name}
        ppos = 0
        while True:
            pidx = block.find(param_open, ppos)
            if pidx < 0:
                break
            kstart = pidx + len(param_open)
            kend = block.find("\"", kstart)
            if kend < 0:
                break
            key = block[kstart:kend].strip()
            gt = block.find(">", kend)
            if gt < 0:
                return []
            val_end = block.find(param_close, gt + 1)
            if val_end < 0:
                # Truncated/unterminated parameter inside DSML block -> reject whole block safely!
                return []
            raw_val = block[gt + 1 : val_end].strip()
            try:
                act[key] = json.loads(raw_val)
            except ValueError:
                act[key] = raw_val
            ppos = val_end + len(param_close)
        if name:
            acts.append(act)
        pos = close + len(inv_close)
    return acts
