"""Settings, later ones winning: defaults, bundled conf inside a packaged Glide.app,
~/.config/glide/glide.conf (TOML), ~/.config/glide/config.json, and the chosen model
set (`models`, see SETS). Keys resolve from env -> conf -> macOS login Keychain."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

_DS_FAST = {
    "provider": "openai",
    "model": "deepseek-v4.1-flash-1214",
    "api": "chat",
    "extra": {"reasoning_effort": "none"},
}
_DS_PRECISE = {
    "provider": "openai",
    "model": "deepseek-v4.1-flash-1214",
    "api": "chat",
    "extra": {"reasoning_effort": "none"},
    "think_extra": {"reasoning_effort": "low"},
}

DEFAULTS = {
    # Sub-second semantic gate, fast router, and text planner.
    "planner": dict(_DS_FAST),
    # Fast multimodal verification & visual check.
    "vision": dict(_DS_FAST),
    # Primary visual-action computer-use planner (~1s/step on local gateway).
    "precise": dict(_DS_PRECISE),
    # Fast hands (reflex.py): sub-second non-reasoning vision loop.
    "reflex": {
        **_DS_FAST,
        "every_s": 0.25,
        "at_once": 4,
        "shot_px": 960,
        "check_s": 4,
    },
    # System-2 Code Brain & Onsight-CUA local shell/file tools:
    # synthesizes 30-60 Hz sandboxed visual/audio controllers, pure-math solvers,
    # and runs secret-isolated local shell/file workflows (set allow_shell=False for GUI-only evals).
    "system2": {
        **_DS_PRECISE,
        "allow_controller": True,
        "allow_solve": True,
        "allow_shell": False,
    },
    # Streaming ASR (Doubao SeedASR 2.0) with natural 800ms pause endpointing.
    "asr": {
        "url": "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
        "resource": "volc.seedasr.sauc.duration",
        "end_window_ms": 800,
        "app_id_key": "DOUBAO_ASR_APP_ID",
        "token_key": "DOUBAO_ASR_ACCESS_TOKEN",
    },
    # Unified full-duplex frontend. Glide v3 defaults to Option A: ultra-fast intranet
    # streaming ASR + DeepSeek-V4.1-Flash (372ms TTFT Stream-and-Act S1 + Shared 32K KV S2),
    # with pluggable `openai` (intranet gpt-realtime-2.1) and `minicpm` (MiniCPM-o 5.5 Omni).
    "realtime": {
        "enabled": True,
        "provider": "openai",
        "model": "",
        "lang": "zh",
        "slices": 1,
        "plan_shot_px": 1280,
        "plan_shot_quality": 0.68,
        "front_only": False,
        "som": True,
        "shared_kv": True,
        "kv_compact_at": 6,
        "kv_keep_tail": 2,
        "kv_live_images": 2,
        "kv_keep_images": 1,
        "element_chars": 3600,
        "stream_act": True,
        "speak_chars": 32,
        "silence_ms": 450,
        "max_rounds": 24,
        "speak": True,
        "barge_in": True,
        "listen_idle_s": 1800,
        "confirm_s": 1.2,
        "voice": "Tingting",
        "rate": 280,
    },
    "max_steps": 15,
    "speak": False,
}

PROVIDERS = {
    "minicpm": {"base_url": "wss://14.17.59.249:18455/v1/realtime", "key": "MINICPMO_API_KEY"},
    "openai": {"base_url": "https://api.openai.com/v1", "key": "OPENAI_API_KEY"},
    "qwen": {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "key": "DASHSCOPE_API_KEY"},
    "volcano": {"base_url": "https://ark.cn-beijing.volces.com/api/v3", "key": "ARK_API_KEY"},
    "google": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key": "GEMINI_API_KEY"},
}

_SEED_FAST = {"provider": "volcano", "model": "doubao-seed-2-0-lite-260428", "api": "chat", "extra": {"thinking": {"type": "disabled"}}}
_SEED = {
    "provider": "volcano",
    "model": "doubao-seed-2-1-pro-260628",
    "extra": {"thinking": {"type": "disabled"}},
    "api": "chat",
    "coords": "point",
    "think_extra": {"thinking": {"type": "enabled"}},
}

ROLES = ("planner", "vision", "precise", "reflex")

SETS = {
    # Glide v3 flagship default (Option A): Doubao streaming ASR + intranet DeepSeek-V4.1-Flash
    # (372 ms TTFT Stream-and-Act System 1 + Shared 32K KV-Cache System 2 + BeliefState/ActionArbiter).
    "deepseek": {},
    # Option B: Native audio-to-audio Realtime WebSocket (intranet gpt-realtime-2.1) + DeepSeek S2.
    "openai": {
        "realtime": {"provider": "openai", "model": "gpt-realtime-2.1"},
    },
    # Option C: Native full-duplex omni MiniCPM-o 5.5 (local VAD anti-snowball) + DeepSeek S2.
    "minicpm": {
        "realtime": {"provider": "minicpm", "model": "minicpm-o5-5-realtime", "lang": "zh", "slices": 1},
    },
    # Volcano Engine alone: Doubao ASR listens, Doubao Seed operates.
    "volcano": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED, "reflex": _SEED_FAST, "realtime": {"provider": "openai", "model": ""}},
    # Realtime frontend listens, Doubao Seed operates.
    "mixed": {"planner": _SEED_FAST, "vision": _SEED, "precise": _SEED, "realtime": {"provider": "openai", "model": "gpt-realtime-2.1"}},
}

CONFIG_PATH = Path.home() / ".config" / "glide" / "config.json"
CONF_PATH = Path.home() / ".config" / "glide" / "glide.conf"
SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "Glide"


def _http_to_ws(base_url: str) -> str:
    """Convert an HTTP(S) or WS(S) base URL to its corresponding realtime endpoint URL."""
    clean = base_url.rstrip("/")
    parts = urlsplit(clean)
    scheme = "wss" if parts.scheme == "https" else ("ws" if parts.scheme == "http" else parts.scheme)
    path = parts.path if parts.path.endswith("/realtime") else (parts.path + "/realtime")
    return urlunsplit((scheme, parts.netloc, path, parts.query, parts.fragment))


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
        return (tomllib.loads if path.suffix == ".conf" else json.loads)(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def managed() -> bool:
    packaged = Path(os.environ.get("GLIDE_BUNDLED_CONF") or "/nowhere")
    return packaged.is_file() and any(str(v).strip() for v in _read(packaged).get("keys", {}).values())


def conf_files() -> list[Path]:
    packaged = os.environ.get("GLIDE_BUNDLED_CONF")
    return [*([Path(packaged)] if packaged else []), *([] if managed() else [CONF_PATH])]


def conf() -> dict:
    out: dict = {}
    for path in conf_files():
        if path.is_file():
            _merge(out, _read(path))
    return out


def at_providers(cfg: dict) -> dict:
    """Resolve provider references into base_url and key names for every role."""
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
        cfg["realtime"] = {"url": _http_to_ws(spec["base_url"]), "key": spec["key"], **rt}
    return cfg


def load_file(path: str | Path, models: str | None = None) -> dict:
    """Load settings from a specific TOML/JSON file (for headless & benchmark runs)."""
    cfg = json.loads(json.dumps({**DEFAULTS, "providers": PROVIDERS, "sets": SETS, "models": "deepseek"}))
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
    """Load active settings with the selected model set."""
    cfg = json.loads(json.dumps({**DEFAULTS, "providers": PROVIDERS, "sets": SETS, "models": "deepseek"}))
    team = {k: v for k, v in conf().items() if k != "keys"}
    user = _read(CONFIG_PATH) if CONFIG_PATH.is_file() else {}
    _merge(cfg, team)
    if managed():
        user = {"models": user["models"]} if user.get("models") in cfg["sets"] else {}
    _merge(cfg, user)
    cfg["models"] = models or cfg["models"]
    if cfg["models"] not in cfg["sets"]:
        raise ValueError(f"models = {cfg['models']!r}: choose one of {', '.join(cfg['sets'])}")
    for role, spec in cfg["sets"][cfg["models"]].items():
        if "model" in spec and role in ROLES:
            for k in ("provider", "base_url", "key", "extra", "api", "coords", "think_extra"):
                cfg[role].pop(k, None)
        cfg[role].update(json.loads(json.dumps(spec)))
    return at_providers(cfg)


PARTS = {
    "precise": "Visual task execution",
    "realtime": "Live voice session",
    "asr": "Speech recognition",
    "reflex": "Fast reflex hands",
    "planner": "Semantic routing & intent gate",
    "vision": "Visual verification",
}


def _is_native_minicpm(cfg: dict) -> bool:
    rt = cfg.get("realtime") or {}
    model = str(rt.get("model") or "").lower().strip()
    if not rt.get("enabled") or not model:
        return False
    proto = str(rt.get("protocol") or "").lower().strip()
    return proto in ("minicpm", "minicpm-o", "minicpm_realtime", "map.realtime") or "minicpm" in model


def needs(cfg: dict) -> dict[str, list[str]]:
    if _is_native_minicpm(cfg):
        out = {"realtime": [cfg["realtime"]["key"]]}
        if cfg.get("precise", {}).get("key"):
            out["precise"] = [cfg["precise"]["key"]]
        return out
    out = {role: [cfg[role]["key"]] for role in ROLES}
    out["asr"] = [cfg["asr"]["app_id_key"], cfg["asr"]["token_key"]]
    if cfg["realtime"].get("enabled") and cfg["realtime"].get("model"):
        out["realtime"] = [cfg["realtime"]["key"]]
    return out


def fit(cfg: dict) -> dict:
    """Gracefully degrade features whose keys are unset, reporting availability to the app."""
    has = functools.cache(lambda name: bool(secret(name)))
    need = needs(cfg)
    lack = {part: [k for k in keys if not has(k)] for part, keys in need.items()}
    if _is_native_minicpm(cfg):
        miss_rt = lack.get("realtime") or []
        miss_s2 = lack.get("precise") or []
        off = {"tasks": list(miss_rt), "voice": list(miss_rt)}
        cfg["off"] = {k: v for k, v in off.items() if v}

        def missing(keys: list[str]) -> str:
            return "Missing " + ", ".join(keys)

        def row(name: str, gone: list[str], other: str = "") -> dict:
            return {"name": name, "state": "off" if gone else "part" if other else "on", "note": missing(gone) if gone else other}

        s2_note = f"{missing(miss_s2)}; System 1 handles tasks directly" if (miss_s2 and not miss_rt) else ""
        rows = [
            row("System 1 — Native full-duplex omni (MiniCPM-o 5.5)", miss_rt),
            row("System 2 — Async deep reasoning & complex tasks (DeepSeek)", miss_rt, s2_note),
            row("Voice (native audio + amplitude echo gate, no external ASR)", miss_rt),
        ]
        sets = []
        for name in cfg["sets"]:
            try:
                keys = dict.fromkeys(k for ks in needs(load(name)).values() for k in ks)
                sets.append({"name": name, "missing": [k for k in keys if not has(k)]})
            except (KeyError, TypeError, ValueError):
                sets.append({"name": name, "missing": ["?"]})
        parts: dict[str, list[str]] = {cfg["realtime"]["key"]: ["System 1 native full-duplex omni (voice, vision, fast actions)"]}
        if s2_key := cfg.get("precise", {}).get("key"):
            parts.setdefault(s2_key, []).append("System 2 async deep reasoning, multi-step visual planning & 60Hz controllers")
        cfg["setup"] = {
            "managed": managed(),
            "models": cfg["models"],
            "sets": sets,
            "features": rows,
            "conf": str(CONF_PATH),
            "keys": [{"name": k, "set": has(k), "for": ", ".join(v)} for k, v in parts.items()],
            "tasks_off": why_off(cfg, "tasks"),
            "voice_off": why_off(cfg, "voice"),
        }
        if managed():
            cfg["setup"].update(sets=[s for s in sets if not s["missing"] or s["name"] == cfg["models"]], features=[], keys=[], conf="")
        return cfg

    models, instead = {r: cfg[r] for r in ROLES}, {}
    for role, others in (("planner", ("vision", "precise")), ("vision", ("planner", "precise"))):
        if lack[role] and (other := next((o for o in others if not lack[o]), None)):
            cfg[role], instead[role] = dict(models[other]), models[other]["model"]
    if "planner" in instead:
        cfg["judge_s"] = 3
    worker = "precise" if cfg["realtime"].get("enabled") else "planner"
    off = {"tasks": [] if worker in instead else lack[worker]}
    off["voice"] = [*lack["asr"], *(k for k in off["tasks"] if k not in lack["asr"])]
    off["fast"] = lack["reflex"]
    cfg["off"] = {k: v for k, v in off.items() if v}
    deaf = lack.get("realtime")
    if deaf or off["voice"]:
        cfg["realtime"]["model"] = ""
    if off["fast"]:
        cfg["reflex"]["model"] = ""
    s2 = cfg.get("system2")
    if isinstance(s2, dict) and s2.get("key") and not has(s2["key"]) and not lack["precise"]:
        flags = {k: v for k, v in s2.items() if k.startswith("allow_")}
        cfg["system2"] = {**cfg["precise"], **flags}

    def missing(keys: list[str]) -> str:
        return "Missing " + ", ".join(keys)

    def row(name: str, gone: list[str], other: str = "") -> dict:
        return {"name": name, "state": "off" if gone else "part" if other else "on", "note": missing(gone) if gone else other}

    def by(role: str) -> str:
        return f"{missing(lack[role])}; handled by {instead[role]}" if role in instead else ""

    rows = [
        row("Typed tasks", off["tasks"]),
        row("Voice", off["voice"], f"{missing(deaf)}; falling back to ASR" if deaf else ""),
    ]
    if not off["tasks"]:
        rows += [row("Reflex (fast motion)", off["fast"]), row("Post-action visual check", [], by("vision"))]
        if not off["voice"]:
            rows.append(row("Semantic turn detection", [], by("planner")))
    sets = []
    for name in cfg["sets"]:
        try:
            keys = dict.fromkeys(k for ks in needs(load(name)).values() for k in ks)
            sets.append({"name": name, "missing": [k for k in keys if not has(k)]})
        except (KeyError, TypeError, ValueError):
            sets.append({"name": name, "missing": ["?"]})
    parts: dict[str, list[str]] = {}
    for part, keys in need.items():
        for k in keys:
            parts.setdefault(k, []).append(PARTS[part])
    cfg["setup"] = {
        "managed": managed(),
        "models": cfg["models"],
        "sets": sets,
        "features": rows,
        "conf": str(CONF_PATH),
        "keys": [{"name": k, "set": has(k), "for": ", ".join(v)} for k, v in parts.items()],
        "tasks_off": why_off(cfg, "tasks"),
        "voice_off": why_off(cfg, "voice"),
    }
    if managed():
        cfg["setup"].update(sets=[s for s in sets if not s["missing"] or s["name"] == cfg["models"]], features=[], keys=[], conf="")
    return cfg


def why_off(cfg: dict, what: str) -> str:
    gone = cfg.get("off", {}).get(what)
    if not gone:
        return ""
    why = "App bundle is not configured" if managed() else f"Missing {', '.join(gone)} (Menu Bar -> Settings)"
    if what == "tasks":
        return f"Tasks unavailable: {why}"
    return f"Voice unavailable: {why}" + ("" if "tasks" in cfg["off"] else ". Typing still works")


def secret(name: str) -> str | None:
    if managed():
        return str(conf()["keys"].get(name) or "").strip() or None
    if os.environ.get(name):
        return os.environ[name]
    if v := str(conf().get("keys", {}).get(name) or "").strip():
        return v
    if name == "MINICPMO_API_KEY":
        key_file = str((conf().get("minicpm") or {}).get("key_file") or "").strip()
        candidates = [Path(key_file).expanduser()] if key_file else []
        candidates.append(Path.home() / ".config" / "minicpmo-node4" / "team.key")
        for kp in candidates:
            try:
                if kp.is_file():
                    val = kp.read_text(encoding="utf-8").strip()
                    if val:
                        return val
            except OSError:
                continue
    if sys.platform != "darwin":
        return None
    r = subprocess.run(
        ["/usr/bin/security", "find-generic-password", "-s", "dev.glide.app", "-a", name, "-w"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def session() -> tuple[int, str]:
    if os.environ.get("GLIDE_TOKEN"):
        return int(os.environ.get("GLIDE_PORT", "8777")), os.environ["GLIDE_TOKEN"]
    d = json.loads((SUPPORT_DIR / "session.json").read_text(encoding="utf-8"))
    return int(d["port"]), d["token"]
