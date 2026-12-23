"""Settings, later ones winning: these defaults, the team conf file
~/.config/glide/glide.conf (TOML, installed by `make app` from ./glide.conf;
holds the API keys under [keys]), then a personal ~/.config/glide/config.json.
Keys are looked up in the environment, then glide.conf, then the login
Keychain (service dev.glide.app)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

DEFAULTS = {
    # Text-only planner: reads the accessibility element list. Fast.
    "planner": {
        "base_url": "https://token-nj.local.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "qwen3.8-flash",
        "extra": {"reasoning_effort": "none"},
    },
    # Used only when the element list is not enough and a screenshot is needed.
    "vision": {
        "base_url": "https://token-nj.local.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "gpt-6-luna",
        "extra": {"reasoning_effort": "low"},
    },
    # Takes over precise, step-by-step work (drawing, aligning) and tasks the
    # realtime model keeps failing: the model OpenAI built Skydive on.
    "precise": {
        "base_url": "https://token-nj.local.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "gpt-6.1-terra",
        "extra": {"reasoning_effort": "low"},
    },
    # The fast hands (reflex.py): a small vision model that does not think, for
    # what is gone within a second. It must answer in coordinates 0-1000.
    "reflex": {
        "base_url": "https://token-nj.local.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "qwen3.7-flash",
        "extra": {"reasoning_effort": "none"},
        "every_s": 0.3,  # a look this often
        "at_once": 3,  # looks under way at the same time
        "shot_px": 960,
        "check_s": 4,  # the strong model looks in this long after its last answer
    },
    # Doubao streaming ASR (SeedASR 2.0) with a second, non-streaming pass per
    # sentence: partial text while you talk, the more accurate text when a
    # sentence ends. end_window_ms is the pause that ends a sentence.
    "asr": {
        "url": "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
        "resource": "volc.seedasr.sauc.duration",
        "end_window_ms": 700,
        "app_id_key": "DOUBAO_ASR_APP_ID",
        "token_key": "DOUBAO_ASR_ACCESS_TOKEN",
    },
    # Always-listening mode on a realtime model: it hears the audio itself,
    # sees the newest screenshot and acts through tool calls. enabled=false
    # goes back to speech recognition + planner loop.
    "realtime": {
        "enabled": True,
        "url": "wss://token-nj.local.lexmount.net/v1/realtime",
        "key": "OPENAI_API_KEY",
        "model": "gpt-realtime-2.1",
        "silence_ms": 500,
        "max_rounds": 24,  # a drawing takes a dozen parts, each looked at
        "speak": True,  # read replies aloud (macOS say)
        # true keeps the mic open while Glide speaks (only with headphones:
        # through speakers it hears itself). false pauses the mic meanwhile, so
        # only the first short sentence is spoken and the rest stays in the bar.
        "barge_in": False,
        "voice": "Tingting",
        "rate": 230,
    },
    "max_steps": 15,
    "speak": False,  # read final answers aloud with macOS `say`
}

CONFIG_PATH = Path.home() / ".config" / "glide" / "config.json"
CONF_PATH = Path.home() / ".config" / "glide" / "glide.conf"
SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Glide"


def conf() -> dict:
    try:
        return tomllib.loads(CONF_PATH.read_text())
    except FileNotFoundError:
        return {}


def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    team = {k: v for k, v in conf().items() if k != "keys"}
    user = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.is_file() else {}
    for layer in (team, user):
        for k, v in layer.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if v := str(conf().get("keys", {}).get(name) or "").strip():
        return v
    if sys.platform != "darwin":
        return None
    r = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", "dev.glide.app", "-a", name, "-w"],
                       capture_output=True, text=True, check=False)
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def session() -> tuple[int, str]:
    """Port and token of the running Glide.app."""
    if os.environ.get("GLIDE_TOKEN"):
        return int(os.environ.get("GLIDE_PORT", "8777")), os.environ["GLIDE_TOKEN"]
    d = json.loads((SUPPORT_DIR / "session.json").read_text())
    return int(d["port"]), d["token"]
