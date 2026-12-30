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
                      front_only: bool = False, max_width: int = 1280, quality: float = 0.7) -> dict:
        body: dict = {"screenshot": screenshot, "ax_ms": ax_ms, "front_only": front_only, "max_width": max_width,
                      "quality": quality}
        if mark:
            body["mark"] = mark
        return await self.call("/observe", body)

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
