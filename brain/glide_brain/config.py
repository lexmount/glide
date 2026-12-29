"""Settings, later ones winning: these defaults, the conf file inside a packaged
Glide.app if there is one, the team conf file ~/.config/glide/glide.conf (TOML,
installed by `make app` from ./glide.conf; holds the API keys under [keys]), a personal
~/.config/glide/config.json, then the chosen set of models (`models`, see SETS). Keys are looked up in the environment, then in
the conf files, then in the login Keychain (service dev.glide.app)."""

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
        "base_url": "https://token.dev.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "qwen3.8-flash",
        "extra": {"reasoning_effort": "none"},
    },
    # Used only when the element list is not enough and a screenshot is needed.
    "vision": {
        "base_url": "https://token.dev.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "gpt-6-luna",
        "extra": {"reasoning_effort": "low"},
    },
    # Takes over precise, step-by-step work (drawing, aligning) and tasks the
    # realtime model keeps failing: the model OpenAI built Skydive on.
    "precise": {
        "base_url": "https://token.dev.lexmount.net/v1",
        "key": "OPENAI_API_KEY",
        "model": "gpt-6.1-terra",
        "extra": {"reasoning_effort": "low"},
    },
    # The fast hands (reflex.py): a small vision model that does not think, for
    # what is gone within a second. It must answer in coordinates 0-1000.
    "reflex": {
        "base_url": "https://token.dev.lexmount.net/v1",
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
        "url": "wss://token.dev.lexmount.net/v1/realtime",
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

# Where a model is served: a role that names a `provider` gets its address and
# key from here. Both can be changed under [providers.<name>] in glide.conf.
PROVIDERS = {
    "tokenhub": {"base_url": "https://token.dev.lexmount.net/v1", "key": "OPENAI_API_KEY"},
    "volcano": {"base_url": "https://ark.cn-beijing.volces.com/api/v3", "key": "ARK_API_KEY"},
}

_SEED_FAST = {"provider": "volcano", "model": "doubao-seed-2-0-lite-260428", "extra": {"thinking": {"type": "disabled"}}}
_SEED = {"provider": "volcano", "model": "doubao-seed-2-1-pro-260628", "extra": {"thinking": {"type": "disabled"}},
         "api": "chat", "coords": "point", "think_extra": {"thinking": {"type": "enabled"}}}

ROLES = ("planner", "vision", "precise", "reflex")

# Sets of models that work together, chosen with `models = "..."`. A set only
# changes what it names. Add or adjust one under [sets.<name>.<role>] in glide.conf.
SETS = {
    "openai": {},  # the defaults above
    # What the company gateway serves today: it has no realtime model, no GPT-6.1
    # Terra and no Qwen3.7 Flash. Doubao speech recognition listens instead.
    "internal": {"precise": {"provider": "tokenhub", "model": "gpt-6.2-sol", "extra": {"reasoning_effort": "low"}},
                 "reflex": {"provider": "tokenhub", "model": "qwen3.8-flash", "extra": {"reasoning_effort": "none"}},
                 "realtime": {"model": ""}},
    # Volcano Engine alone: Doubao speech recognition listens, Doubao Seed does the rest.
    "volcano": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED, "reflex": _SEED_FAST, "realtime": {"model": ""}},
    # GPT realtime listens and takes the first step, Doubao Seed does the rest.
    "mixed": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED},
}

CONFIG_PATH = Path.home() / ".config" / "glide" / "config.json"
CONF_PATH = Path.home() / ".config" / "glide" / "glide.conf"
SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Glide"


def _merge(into: dict, layer: dict, deep: bool = False) -> None:
    for k, v in layer.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            if deep or k in ("keys", "providers", "sets"):
                _merge(into[k], v, deep=True)
            else:
                into[k].update(v)
        else:
            into[k] = json.loads(json.dumps(v))


def conf_files() -> list[Path]:
    packaged = os.environ.get("GLIDE_BUNDLED_CONF")
    return [*([Path(packaged)] if packaged else []), CONF_PATH]


def conf() -> dict:
    """The conf file packaged inside the app, if any, then the user's own over it."""
    out: dict = {}
    for path in conf_files():
        if path.is_file():
            _merge(out, tomllib.loads(path.read_text()))
    return out


def load() -> dict:
    cfg = json.loads(json.dumps({**DEFAULTS, "providers": PROVIDERS, "sets": SETS, "models": "openai"}))
    team = {k: v for k, v in conf().items() if k != "keys"}
    user = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.is_file() else {}
    _merge(cfg, team)
    _merge(cfg, user)
    if cfg["models"] not in cfg["sets"]:
        raise ValueError(f"models = {cfg['models']!r}: choose one of {', '.join(cfg['sets'])}")
    for role, spec in cfg["sets"][cfg["models"]].items():
        if "model" in spec and role in ROLES:  # another model: nothing that was said about the old one holds
            for k in ("provider", "base_url", "key", "extra", "api", "coords", "think_extra"):
                cfg[role].pop(k, None)
        cfg[role].update(json.loads(json.dumps(spec)))
    for role in ROLES:
        if where := cfg[role].get("provider"):
            cfg[role] = {**cfg["providers"][where], **cfg[role]}
    return cfg


def tell_app(cfg: dict) -> None:
    """For the app's menu: which sets of models there are and which one is on."""
    SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    (SUPPORT_DIR / "models.json").write_text(json.dumps({"now": cfg["models"], "all": list(cfg["sets"])}))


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
