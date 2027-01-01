"""Client for Glide.app's local endpoints: observe the screen, act, show status."""

from __future__ import annotations

import httpx

from . import config


class Hands:
    def __init__(self):
        port, token = config.session()
        self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", headers={"X-Glide-Token": token},
                                      timeout=30, trust_env=False)

    async def call(self, path: str, body: dict | None = None) -> dict:
        r = await self.http.post(path, json=body or {})
        return r.json()

    async def setup(self, about: dict) -> None:
        """Tell the app which features are on, for its menu and settings."""
        try:
            await self.call("/setup", about)
        except (httpx.HTTPError, ValueError):
            pass

    async def observe(self, screenshot: bool = False, mark: list[float] | None = None, ax_ms: int = 2500,
                      front_only: bool = False, max_width: int = 1280, quality: float = 0.7,
                      ruler: bool = False, ruler_mode: str = "", som: bool = False) -> dict:
        body: dict = {"screenshot": screenshot, "ax_ms": ax_ms, "front_only": front_only, "max_width": max_width,
                      "quality": quality}
        if mark:
            body["mark"] = mark
        if ruler_mode:
            body["ruler_mode"] = ruler_mode
        elif ruler:
            body["ruler"] = True
        if som:
            body["som"] = True
        return await self.call("/observe", body)

    async def play_audio(self, pcm_f32_b64: str, sample_rate: float = 24000.0, gen: int = 0) -> None:
        """Stream one mono float32 audio chunk to the host's echo-gated playback engine."""
        if not pcm_f32_b64:
            return
        try:
            await self.call("/audio/play", {"pcm_f32": pcm_f32_b64, "sample_rate": float(sample_rate), "gen": int(gen)})
        except (httpx.HTTPError, ValueError):
            pass

    async def flush_audio(self, gen: int | None = None) -> None:
        """Immediately stop and discard queued speaker playback (barge-in / stop)."""
        body = {"gen": int(gen)} if gen is not None else {}
        try:
            await self.call("/audio/flush", body)
        except (httpx.HTTPError, ValueError):
            pass

    async def set_speaking(self, active: bool) -> None:
        """Inform host acoustic echo gate when external speech playback starts or stops."""
        try:
            await self.call("/audio/speaking", {"active": bool(active)})
        except (httpx.HTTPError, ValueError):
            pass

    async def act(self, op: dict) -> dict:
        return await self.call("/act", op)

    async def note(self, text: str) -> None:
        """What a wait is due to, beside the state in the bar; empty takes it away."""
        try:
            await self.call("/note", {"text": text})
        except (httpx.HTTPError, ValueError):
            pass

    async def status(self, state: str, text: str | None = None, steps: list[str] | None = None) -> None:
        body: dict = {"state": state}
        if text is not None:
            body["text"] = text
        if steps is not None:
            body["steps"] = steps
        try:
            await self.call("/status", body)
        except httpx.HTTPError:
            pass


def make_hands(backend: str = "auto", **kwargs):
    """Return macOS `Hands` (Glide.app HTTP client), `MacOSVMHands`, or in-process `LinuxHands`."""
    import sys

    choice = backend.lower().strip()
    if choice == "auto":
        choice = "linux" if sys.platform.startswith("linux") else "mac"
    if choice == "linux":
        from .linux_hands import LinuxHands

        return LinuxHands(**kwargs)
    if choice in ("macos_vm", "macos-vm", "mac_vm"):
        from .macos_vm_hands import MacOSVMHands

        return MacOSVMHands(**kwargs)
    return Hands()
