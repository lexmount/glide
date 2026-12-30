"""Dynamic speech-recognition context gathered purely from runtime environment.

Collects installed application names, live on-screen UI labels (in any language),
and recent dialog turns so ASR transcribes proper nouns and visible labels accurately
without any hardcoded command phrase lists or regex filters.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import time
from pathlib import Path

from . import config
from .text_utils import is_meaningful_label

CACHE = config.SUPPORT_DIR / "lexicon.json"
CONTACTS_TTL = 30 * 60
SCREEN_KEEP = 300
_SCREEN_ROLES = frozenset({
    "StaticText", "Button", "Cell", "Row", "Link", "MenuItem", "Tab", "RadioButton", "Heading",
})


def _split_contact_names(raw: str) -> list[str]:
    """Split a comma-separated participant title without regexes."""
    s = (raw or "").replace("\uff0c", ",").replace("\u3001", ",")
    return [part.strip() for part in s.split(",") if 1 < len(part.strip()) <= 24]


class Lexicon:
    """Zero-hardcoding dynamic hotword and dialog-context store for streaming ASR."""

    def __init__(self, *, contact_cmd: str = "") -> None:
        self.contacts: list[str] = []
        self.contacts_at: float = 0.0
        self.contact_cmd = contact_cmd.strip()
        self.apps: list[str] = []
        self.screen: dict[str, float] = {}  # label -> last seen unix time
        self.heard: list[str] = []  # recent user utterances, newest last
        self.now_app = ""
        self.now_names: list[str] = []
        self._refresh_lock = asyncio.Lock()
        self._load()

    def _load(self) -> None:
        try:
            d = json.loads(CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.contacts = list(d.get("contacts") or d.get("feishu") or [])
        self.contacts_at = float(d.get("contacts_at") or d.get("feishu_at") or 0.0)
        self.screen = dict(d.get("screen") or {})

    def _save(self) -> None:
        try:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.touch(mode=0o600)
            CACHE.write_text(
                json.dumps(
                    {"contacts": self.contacts, "contacts_at": self.contacts_at, "screen": self.screen},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            CACHE.chmod(0o600)
        except OSError:
            pass

    async def refresh_contacts(self, log=print) -> None:
        """Optionally load dynamic contact names when a user-configured CLI provider is set."""
        if not self.contact_cmd:
            return
        async with self._refresh_lock:
            if time.time() - self.contacts_at < CONTACTS_TTL and self.contacts:
                return
            proc = None
            try:
                args = shlex.split(self.contact_cmd)
                if not args:
                    return
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                out, _ = await asyncio.wait_for(proc.communicate(), 15)
                data = json.loads(out)
            except (OSError, ValueError, TimeoutError, asyncio.TimeoutError) as exc:
                if proc is not None and proc.returncode is None:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
                log(f"lexicon: contact provider unavailable ({type(exc).__name__})")
                return
            raw_items = data if isinstance(data, list) else (data.get("names") if isinstance(data, dict) else [])
            if not isinstance(raw_items, list):
                return
            names: list[str] = []
            seen: set[str] = set()
            for entry in raw_items:
                if isinstance(entry, str):
                    text = entry
                elif isinstance(entry, dict):
                    text = str(entry.get("name") or "")
                else:
                    continue
                for name in _split_contact_names(text):
                    if name not in seen:
                        seen.add(name)
                        names.append(name)
            if names:
                self.contacts, self.contacts_at = names, time.time()
                self._save()
                log(f"lexicon: loaded {len(names)} contact names")

    def see(self, obs: dict) -> None:
        """Record meaningful short labels currently visible on screen (all languages)."""
        now = time.time()
        names: list[str] = []
        for el in obs.get("elements") or []:
            label = (el.get("name") or "").strip()
            if el.get("role") in _SCREEN_ROLES and is_meaningful_label(label):
                names.append(label)
                self.screen[label] = now
        self.now_app = obs.get("app") or ""
        self.now_names = names[:60]
        if len(self.screen) > SCREEN_KEEP:
            keep = sorted(self.screen.items(), key=lambda kv: kv[1], reverse=True)[:SCREEN_KEEP]
            self.screen = dict(keep)
        self._save()

    def set_apps(self, names: list[str]) -> None:
        self.apps = [n.strip() for n in names if 1 < len(n.strip()) <= 28]

    def remember(self, text: str) -> None:
        cleaned = (text or "").strip()
        if cleaned:
            self.heard = (self.heard + [cleaned])[-5:]

    def hotwords(self) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        recent = sorted(self.screen, key=self.screen.get, reverse=True)
        for word in self.apps + self.contacts + recent:
            if word not in seen:
                seen.add(word)
                out.append(word)
        return out[:2000]

    def corpus(self) -> dict:
        ctx: dict = {"hotwords": [{"word": w} for w in self.hotwords()]}
        data = [{"text": t} for t in self.heard[-3:]]
        if self.now_app and self.now_names:
            data.append({"text": f"Active app {self.now_app}: " + ", ".join(self.now_names[:40])})
        if data:
            ctx["context_type"] = "dialog_ctx"
            ctx["context_data"] = data
        return {"context": json.dumps(ctx, ensure_ascii=False)}
