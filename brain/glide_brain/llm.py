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


    async def act(self, system: str, text: str, image: str | None, max_tokens: int = 1500) -> dict:
        """One JSON object from the Responses API, streamed: it answers a
        screenshot about a second sooner than chat completions do."""
        t0 = time.perf_counter()
        content: list[dict] = [{"type": "input_text", "text": text}]
        if image:
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + image})
        effort = (self.spec.get("extra") or {}).get("reasoning_effort", "low")
        body = {"model": self.spec["model"], "stream": True, "max_output_tokens": max_tokens, "reasoning": {"effort": effort},
                "instructions": system, "input": [{"role": "user", "content": content}]}
        last_err = ""
        for attempt in range(3):
            if attempt:
                await asyncio.sleep(attempt * 1.5)
            out = ""
            try:
                async with self.http.stream("POST", self.spec["base_url"].rstrip("/") + "/responses", json=body, timeout=25,
                                            headers={"Authorization": f"Bearer {self.key}"}) as r:
                    if r.status_code != 200:
                        last_err = f"HTTP {r.status_code}: {(await r.aread())[:200]!r}"
                        if r.status_code in (400, 401, 403, 404):
                            break
                        continue
                    async for line in r.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        e = json.loads(line[6:])
                        if e.get("type") == "response.output_text.delta":
                            out += e.get("delta") or ""
                        elif e.get("type") in ("response.failed", "error"):
                            last_err = json.dumps(e.get("response", {}).get("error") or e)[:200]
            except httpx.HTTPError as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                continue
            obj = parse_json(out)
            if obj is not None:
                self.last_ms = (time.perf_counter() - t0) * 1000
                return obj
            last_err = last_err or f"no JSON in reply: {out[:160]!r}"
        raise RuntimeError(f"{self.spec['model']}: {last_err}")


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None
    return None
