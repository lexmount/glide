"""Settings, later ones winning: these defaults, the conf file inside a packaged
Glide.app if there is one, the conf file ~/.config/glide/glide.conf (TOML,
installed by `make app` from ./glide.conf; holds the API keys under [keys]), a personal
~/.config/glide/config.json, then the chosen set of models (`models`, see SETS). Keys are looked up in the environment, then in
the conf files, then in the login Keychain (service dev.glide.app). fit() then makes do with the keys there are.

An app packaged with keys inside is set up already: it goes by its own conf file alone (see managed())."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import ssl
import subprocess
import sys
import tomllib
from pathlib import Path

import certifi

DEFAULTS = {
    # Text-only planner: reads the accessibility element list. Fast.
    "planner": {
        "provider": "qwen",
        "model": "qwen3.8-flash",
        "extra": {"enable_thinking": False},
    },
    # Used only when the element list is not enough and a screenshot is needed.
    "vision": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "extra": {"reasoning_effort": "low"},
    },
    # Takes over precise, step-by-step work (drawing, aligning) and tasks the
    # realtime model keeps failing. On 72 web tasks it did as well as or a little
    # better than GPT-6.1 Terra and GPT-6.2 Sol, in fewer looks.
    "precise": {
        "provider": "openai",
        "model": "gpt-6.3-astra",
        "extra": {"reasoning_effort": "low"},
    },
    # The fast hands (reflex.py): a small vision model that does not think, for
    # what is gone within a second. It must answer in coordinates 0-1000.
    "reflex": {
        "provider": "qwen",
        "model": "qwen3.7-flash",
        "extra": {"enable_thinking": False},
        "every_s": 0.25,  # a look this often
        "at_once": 4,  # looks under way at the same time
        "shot_px": 960,
        "check_s": 4,  # the strong model looks in this long after its last answer
    },
    # System-2 Code Brain: synthesizes 30-60 Hz sandboxed vision/audio controllers,
    # pure-math solvers, and (only when explicitly enabled) desktop shell commands.
    "system2": {
        "provider": "openai",
        "model": "gpt-6.3-astra",
        "extra": {"reasoning_effort": "low"},
        "allow_controller": True,
        "allow_solve": True,
        "allow_shell": False,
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
        "provider": "openai",
        "model": "gpt-realtime-2.1",
        "silence_ms": 500,
        "max_rounds": 24,  # a drawing takes a dozen parts, each looked at
        "speak": True,  # read replies aloud (macOS say)
        # true keeps the mic open while Glide speaks (only with headphones:
        # through speakers it hears itself). false pauses the mic meanwhile, so
        # only the first short sentence is spoken and the rest stays in the bar.
        "barge_in": False,
        "listen_idle_s": 120,  # always listening ends when nothing was asked for so long; 0: never
        "voice": "Tingting",
        "rate": 230,
    },
    "max_steps": 15,
    "speak": False,  # read final answers aloud with macOS `say`
}

# Where a model is served: a role that names a `provider` gets its address and
# key from here. Both can be changed under [providers.<name>] in glide.conf, to
# reach the same models through a gateway.
PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "key": "OPENAI_API_KEY"},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "key": "DASHSCOPE_API_KEY"},
    "volcano": {"base_url": "https://ark.cn-beijing.volces.com/api/v3", "key": "ARK_API_KEY"},
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key": "GEMINI_API_KEY"},
}

_SEED_FAST = {"provider": "volcano", "model": "doubao-seed-2-0-lite-260428", "extra": {"thinking": {"type": "disabled"}}}
_SEED = {"provider": "volcano", "model": "doubao-seed-2-1-pro-260628", "extra": {"thinking": {"type": "disabled"}},
         "api": "chat", "coords": "point", "think_extra": {"thinking": {"type": "enabled"}}}

ROLES = ("planner", "vision", "precise", "reflex")

# Sets of models that work together, chosen with `models = "..."`. A set only
# changes what it names. Add or adjust one under [sets.<name>.<role>] in glide.conf.
SETS = {
    "openai": {},  # the defaults above
    # Volcano Engine alone: Doubao speech recognition listens, Doubao Seed does the rest.
    "volcano": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED, "reflex": _SEED_FAST, "realtime": {"model": ""}},
    # GPT realtime listens and takes the first step, Doubao Seed does the rest.
    "mixed": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED},
}

CONFIG_PATH = Path.home() / ".config" / "glide" / "config.json"
CONF_PATH = Path.home() / ".config" / "glide" / "glide.conf"
WINDOWS = sys.platform == "win32"
SUPPORT_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Glide" if WINDOWS else Path.home() / "Library" / "Application Support" / "Glide"


@functools.cache
def _trusted() -> ssl.SSLContext:
    tls = ssl.create_default_context()
    tls.load_verify_locations(certifi.where())
    return tls


def tls(url: str) -> ssl.SSLContext | None:
    """Whom to trust: the system's certificates and the usual ones. A new Windows PC
    has few of them; its own programs fetch a missing one when they need it."""
    return _trusted() if url.startswith("wss:") else None


def has_os_sandbox() -> bool:
    """True only when this host can enforce an OS-level process sandbox
    (macOS Seatbelt `/usr/bin/sandbox-exec`, or Linux `pyseccomp`).
    No OS sandbox -> no generated code (`solve` or `controller`)."""
    if sys.platform == "darwin":
        return Path("/usr/bin/sandbox-exec").is_file()
    if sys.platform.startswith("linux"):
        if "pyseccomp" in sys.modules:
            return sys.modules["pyseccomp"] is not None
        try:
            return importlib.util.find_spec("pyseccomp") is not None
        except (ImportError, ValueError):
            return False
    return False


def native(text: str) -> str:
    """What the models are told, in the words of the system Glide runs on."""
    if not WINDOWS:
        return text
    for a, b in (("这台 Mac", "这台 Windows 电脑"), ("程序坞/启动台", "任务栏/开始菜单"), ("cmd+", "ctrl+")):
        text = text.replace(a, b)
    return text


def _merge(into: dict, layer: dict, deep: bool = False) -> None:
    for k, v in layer.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            if deep or k in ("keys", "providers", "sets"):
                _merge(into[k], v, deep=True)
            else:
                into[k].update(v)
        else:
            into[k] = json.loads(json.dumps(v))


def _read(path: Path) -> dict:
    try:
        return (tomllib.loads if path.suffix == ".conf" else json.loads)(path.read_text(encoding="utf-8-sig"))  # Windows editors may put a mark in front
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def managed() -> bool:
    """Whether this app was packaged with its keys inside. Then nothing about them
    is shown, and no file of the user's changes where the models are or their keys."""
    packaged = Path(os.environ.get("GLIDE_BUNDLED_CONF") or "/nowhere")
    return packaged.is_file() and any(str(v).strip() for v in _read(packaged).get("keys", {}).values())


def conf_files() -> list[Path]:
    packaged = os.environ.get("GLIDE_BUNDLED_CONF")
    return [*([Path(packaged)] if packaged else []), *([] if managed() else [CONF_PATH])]


def conf() -> dict:
    """The conf file packaged inside the app, if any, then the user's own over it."""
    out: dict = {}
    for path in conf_files():
        if path.is_file():
            _merge(out, _read(path))
    return out


def at_providers(cfg: dict) -> dict:
    """Give each model that only names its provider the address and key."""
    cfg.setdefault("providers", PROVIDERS)
    for role in ROLES:
        if where := cfg[role].get("provider"):
            cfg[role] = {**cfg["providers"][where], **cfg[role]}
    s2 = cfg.get("system2")
    if isinstance(s2, dict) and (where := s2.get("provider")) and where in cfg["providers"]:
        cfg["system2"] = {**cfg["providers"][where], **s2}
    rt = cfg["realtime"]
    if where := rt.get("provider"):
        spec = cfg["providers"][where]
        cfg["realtime"] = {"url": re.sub("^http", "ws", spec["base_url"].rstrip("/")) + "/realtime", "key": spec["key"], **rt}
    return cfg


def load_file(path: str | Path, models: str | None = None) -> dict:
    """Load settings from a specific TOML/JSON file (for headless & benchmark runs)."""
    cfg = json.loads(json.dumps({**DEFAULTS, "providers": PROVIDERS, "sets": SETS, "models": "openai"}))
    raw = _read(Path(path))
    keys = raw.get("keys") or {}
    for k, v in keys.items():
        if str(v).strip() and not os.environ.get(k):
            os.environ[k] = str(v).strip()
    _merge(cfg, {k: v for k, v in raw.items() if k != "keys"})
    cfg["models"] = models or cfg["models"]
    if cfg["models"] not in cfg["sets"]:
        raise ValueError(f"models = {cfg['models']!r}: choose one of {', '.join(cfg['sets'])}")
    for role, spec in cfg["sets"][cfg["models"]].items():
        if "model" in spec and role in ROLES:
            for k in ("provider", "base_url", "key", "extra", "api", "coords", "think_extra"):
                cfg[role].pop(k, None)
        cfg[role].update(json.loads(json.dumps(spec)))
    return at_providers(cfg)


def load(models: str | None = None) -> dict:
    """The settings, with the chosen set of models or the one named."""
    cfg = json.loads(json.dumps({**DEFAULTS, "providers": PROVIDERS, "sets": SETS, "models": "openai"}))
    team = {k: v for k, v in conf().items() if k != "keys"}
    user = _read(CONFIG_PATH) if CONFIG_PATH.is_file() else {}
    _merge(cfg, team)
    if managed():  # only the choice among its own sets is the user's
        user = {"models": user["models"]} if user.get("models") in cfg["sets"] else {}
    _merge(cfg, user)
    cfg["models"] = models or cfg["models"]
    if cfg["models"] not in cfg["sets"]:
        raise ValueError(f"models = {cfg['models']!r}: choose one of {', '.join(cfg['sets'])}")
    for role, spec in cfg["sets"][cfg["models"]].items():
        if "model" in spec and role in ROLES:  # another model: nothing that was said about the old one holds
            for k in ("provider", "base_url", "key", "extra", "api", "coords", "think_extra"):
                cfg[role].pop(k, None)
        cfg[role].update(json.loads(json.dumps(spec)))
    return at_providers(cfg)


# What each part does, for the app's settings.
PARTS = {"precise": "看屏幕做任务", "realtime": "听你说话", "asr": "语音识别", "reflex": "快手",
         "planner": "判断话是不是对 Glide 说的", "vision": "核对结果"}


def needs(cfg: dict) -> dict[str, list[str]]:
    """The names of the keys each part needs."""
    out = {role: [cfg[role]["key"]] for role in ROLES}
    out["asr"] = [cfg["asr"]["app_id_key"], cfg["asr"]["token_key"]]
    if cfg["realtime"].get("enabled") and cfg["realtime"].get("model"):
        out["realtime"] = [cfg["realtime"]["key"]]
    return out


def fit(cfg: dict) -> dict:
    """Make do with the keys there are. A small job whose model has no key goes to
    another model that can do it; a feature that cannot do without is switched off
    (`off`: its missing keys), and the rest works as usual. `setup` tells the app."""
    has = functools.cache(lambda name: bool(secret(name)))
    need = needs(cfg)
    lack = {part: [k for k in keys if not has(k)] for part, keys in need.items()}
    models, instead = {r: cfg[r] for r in ROLES}, {}
    for role, others in (("planner", ("vision", "precise")), ("vision", ("planner", "precise"))):
        if lack[role] and (other := next((o for o in others if not lack[o]), None)):
            cfg[role], instead[role] = dict(models[other]), models[other]["model"]
    if "planner" in instead:
        cfg["judge_s"] = 4  # GPT-6 Luna judges what was said as well, but takes 2 s instead of 0.7
    worker = "precise" if cfg["realtime"].get("enabled") else "planner"  # (without the front, the planner does the tasks)
    off = {"tasks": [] if worker in instead else lack[worker]}
    off["voice"] = [*lack["asr"], *(k for k in off["tasks"] if k not in lack["asr"])]
    off["fast"] = lack["reflex"]
    cfg["off"] = {k: v for k, v in off.items() if v}
    deaf = lack.get("realtime")
    if deaf or off["voice"]:
        cfg["realtime"]["model"] = ""  # no session: typed tasks need none, and speech recognition can do the listening
    if off["fast"]:
        cfg["reflex"]["model"] = ""
    s2 = cfg.get("system2")
    if isinstance(s2, dict) and s2.get("key") and not has(s2["key"]) and not lack["precise"]:
        flags = {k: v for k, v in s2.items() if k.startswith("allow_")}
        cfg["system2"] = {**cfg["precise"], **flags}

    def missing(keys: list[str]) -> str:
        return "缺少 " + "、".join(keys)

    def row(name: str, gone: list[str], other: str = "") -> dict:
        return {"name": name, "state": "off" if gone else "part" if other else "on", "note": missing(gone) if gone else other}

    def by(role: str) -> str:
        return f"{missing(lack[role])}，由 {instead[role]} 代做" if role in instead else ""

    rows = [row("打字做任务", off["tasks"]),
            row("语音", off["voice"], f"{missing(deaf)}，改由语音识别来听" if deaf else "")]
    if not off["tasks"]:  # what helps with a task
        rows += [row("快手（跟上自己在动的画面）", off["fast"]), row("做完后核对结果", [], by("vision"))]
        if not off["voice"]:
            rows.append(row("分辨是不是在对 Glide 说话", [], by("planner")))
    sets = []
    for name in cfg["sets"]:
        try:
            keys = dict.fromkeys(k for ks in needs(load(name)).values() for k in ks)
            sets.append({"name": name, "missing": [k for k in keys if not has(k)]})
        except (KeyError, TypeError, ValueError):  # a set of the user's own, not written right
            sets.append({"name": name, "missing": ["?"]})
    parts: dict[str, list[str]] = {}
    for part, keys in need.items():
        for k in keys:
            parts.setdefault(k, []).append(PARTS[part])
    cfg["setup"] = {"managed": managed(), "models": cfg["models"], "sets": sets, "features": rows, "conf": str(CONF_PATH),
                    "keys": [{"name": k, "set": has(k), "for": "、".join(v)} for k, v in parts.items()],
                    "tasks_off": why_off(cfg, "tasks"), "voice_off": why_off(cfg, "voice")}
    if managed():
        cfg["setup"].update(sets=[s for s in sets if not s["missing"] or s["name"] == cfg["models"]], features=[], keys=[], conf="")
    return cfg


def why_off(cfg: dict, what: str) -> str:
    """For the user: why tasks or voice cannot be used; empty if they can."""
    gone = cfg.get("off", {}).get(what)
    if not gone:
        return ""
    why = "这个安装包没有配好" if managed() else f"没有配置 {'、'.join(gone)}（{'浮条 ⋯' if WINDOWS else '菜单栏 ◉'} → 设置）"
    if what == "tasks":
        return f"还不能做任务：{why}"
    return f"语音用不了：{why}" + ("" if "tasks" in cfg["off"] else "。可以照常打字")


def secret(name: str) -> str | None:
    if managed():
        return str(conf()["keys"].get(name) or "").strip() or None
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
