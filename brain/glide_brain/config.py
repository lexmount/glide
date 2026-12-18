"""Settings: ~/.config/glide/config.json over these defaults. Keys come from
the environment or the login Keychain (service dev.glide.app), never files."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULTS = {
    # Text-only planner: reads the accessibility element list. Fast.
    "planner": {
        "base_url": "https://litellm.local.lexmount.net/v1",
        "key": "OPENAI_DECISIONS_API_KEY",
        "model": "deepseek-v4.1-flash",
        "extra": {},
    },
    # Used only when the element list is not enough and a screenshot is needed.
    "vision": {
        "base_url": "https://token-nj.local.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "gpt-6-luna",
        "extra": {"reasoning_effort": "low"},
    },
    "asr": {
        "url": "wss://openspeech.bytedance.com/api/v3/speech-to-text/realtime",
        "model": "seed-asr-realtime-2.0",
        "app_id_key": "DOUBAO_ASR_APP_ID",
        "token_key": "DOUBAO_ASR_ACCESS_TOKEN",
    },
    "max_steps": 15,
    "speak": False,  # read final answers aloud with macOS `say`
}

CONFIG_PATH = Path.home() / ".config" / "glide" / "config.json"


def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if CONFIG_PATH.is_file():
        user = json.loads(CONFIG_PATH.read_text())
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def secret(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    if sys.platform != "darwin":
        return None
    r = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", "dev.glide.app", "-a", name, "-w"],
                       capture_output=True, text=True, check=False)
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def session() -> tuple[int, str]:
    """Port and token of the running Glide.app."""
    if os.environ.get("GLIDE_TOKEN"):
        return int(os.environ.get("GLIDE_PORT", "8777")), os.environ["GLIDE_TOKEN"]
    f = Path.home() / "Library/Application Support/Glide/session.json"
    d = json.loads(f.read_text())
    return int(d["port"]), d["token"]
