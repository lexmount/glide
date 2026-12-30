# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright"]
# ///
"""Draw the app icon and the picture at the top of the README.

    uv run docs/art.py            (needs Google Chrome; iconutil comes with macOS)

Writes docs/icon.svg, docs/icon.png, docs/results-{light,dark}.png and app/Resources/Glide.icns.
The scores are the ones in the README tables: change both together."""

import asyncio
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

DOCS = Path(__file__).resolve().parent
ICNS = DOCS.parent / "app/Resources/Glide.icns"

PANELS = [
    ("Interrupted mid-task", "Cekura · 84 tasks", (94.0, 88.1, 67.9)),
    ("Interrupted mid-task", "Full-Duplex-Bench · 498 tasks", (84.7, 95.4, 75.3)),
    ("Web tasks, typed and spoken", "MiniWoB++ · 260 tasks", (80.8, 86.9, 63.1)),
]
GAMES = [
    ("Skydive", 73.4), ("Glide", 37.2), ("NanoSkydive", 23.9), ("Opensky", 20.1),
    ("Freefall", 11.2), ("Open Skydive", 7.8), ("DeskDive", 3.3), ("MiniSkydive", 0.4),
]
NOTE = ("LiveStage and Game Bench results as of December 24, 2026. "
        "The scores come from different builds of Glide; see the notes below.")
THEMES = {
    "light": dict(page="#ffffff", card="#f6f7fb", line="#e3e6ef", ink="#14172b", soft="#565c75", track="#e6e9f2", rest="#8b93ab", glide="#5a55f0"),
    "dark": dict(page="#0d1117", card="#161b26", line="#2a3142", ink="#f1f3fb", soft="#a3abc2", track="#262d3d", rest="#717b96", glide="#8b87ff"),
}


def squircle(c=512, r=412, n=5):
    pts = []
    for i in range(720):
        x, y = math.cos(math.radians(i / 2)), math.sin(math.radians(i / 2))
        pts.append(f"{c + r * math.copysign(abs(x) ** (2 / n), x):.1f},{c + r * math.copysign(abs(y) ** (2 / n), y):.1f}")
    return "M" + "L".join(pts) + "Z"


def arc(r, opacity, width, span=36, c=462):
    a, b = math.radians(45 - span), math.radians(45 + span)
    return (f'<path d="M{c + r * math.cos(a):.1f},{c + r * math.sin(a):.1f}A{r},{r} 0 0 1 {c + r * math.cos(b):.1f},{c + r * math.sin(b):.1f}" '
            f'fill="none" stroke="#fff" stroke-opacity="{opacity}" stroke-width="{width}" stroke-linecap="round"/>')


def icon(small=False):
    """A pointer folded like a glider, with the voice that moves it behind. The
    small one, for 16 and 32 pixels, has one heavier wave."""
    wing = "M0,-262L210,214Q216,236 194,228L0,140L-194,228Q-216,236 -210,214Z"
    at, k = ((440, 440), 0.98) if small else ((424, 424), 0.82)
    waves = arc(372, 0.95, 74, 30) if small else arc(262, 0.95, 44) + arc(364, 0.5, 44)
    body = squircle()
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><defs>
<linearGradient id="bg" x1=".08" y1="0" x2=".92" y2="1"><stop offset="0" stop-color="#4FC3F7"/><stop offset=".45" stop-color="#5272F5"/><stop offset="1" stop-color="#7633E6"/></linearGradient>
<radialGradient id="glow" cx=".26" cy=".1" r=".8"><stop offset="0" stop-color="#fff" stop-opacity=".34"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>
<linearGradient id="edge" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".5"/><stop offset=".5" stop-color="#fff" stop-opacity=".05"/><stop offset="1" stop-color="#fff" stop-opacity=".14"/></linearGradient>
<linearGradient id="fold" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#E6EAFF"/><stop offset="1" stop-color="#AEBBFC"/></linearGradient>
<filter id="drop" x="-20%" y="-20%" width="140%" height="150%"><feDropShadow dx="0" dy="12" stdDeviation="14" flood-color="#0B1020" flood-opacity=".28"/></filter>
<filter id="lift" x="-30%" y="-30%" width="160%" height="170%"><feDropShadow dx="0" dy="16" stdDeviation="20" flood-color="#1E1B4B" flood-opacity=".36"/></filter>
<clipPath id="body"><path d="{body}"/></clipPath><clipPath id="right"><rect x="0" y="-400" width="400" height="800"/></clipPath></defs>
<path d="{body}" fill="url(#bg)" filter="url(#drop)"/><g clip-path="url(#body)"><rect width="1024" height="1024" fill="url(#glow)"/>{waves}
<g filter="url(#lift)"><g transform="translate({at[0]},{at[1]}) rotate(-45) scale({k})" stroke-width="36" stroke-linejoin="round">
<path d="{wing}" fill="#fff" stroke="#fff"/><path d="{wing}" fill="url(#fold)" stroke="url(#fold)" clip-path="url(#right)"/></g></g></g>
<path d="{body}" fill="none" stroke="url(#edge)" stroke-width="5"/></svg>'''


def bar(name, value, unit, digits=1):
    who = "glide" if name == "Glide" else "rest"
    return (f'<div class="row {who}"><span class="name">{name}</span><span class="track"><i style="width:{value}%"></i></span>'
            f'<b>{value:.{digits}f}{unit}</b></div>')


def page(t):
    left = "".join(
        f'<section><h2>{title}</h2><p>{source}</p>' + "".join(bar(n, v, "%") for n, v in zip(("Glide", "Skydive", "Freefall"), scores)) + "</section>"
        for title, source, scores in PANELS)
    right = "<section class='tall'><h2>Timed browser games</h2><p>Game Bench · 50 games · points out of 100</p>" + "".join(bar(n, v, "") for n, v in GAMES) + "</section>"
    return f'''<!doctype html><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0}}body{{width:1040px;background:{t["page"]};color:{t["ink"]};font-family:-apple-system,"SF Pro Display",system-ui,sans-serif;padding:28px 20px 22px}}
header{{display:flex;align-items:center;gap:22px;padding:0 6px 26px}}header svg{{width:116px;height:116px;margin:-8px 0 -8px -10px}}
h1{{font-size:60px;letter-spacing:-.04em;line-height:1}}header p{{font-size:24px;color:{t["soft"]};margin-top:8px;letter-spacing:-.01em}}
main{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}.col{{display:grid;gap:16px}}
section{{background:{t["card"]};border:1px solid {t["line"]};border-radius:18px;padding:20px 22px 18px}}
h2{{font-size:21px;letter-spacing:-.015em}}section>p{{font-size:16px;color:{t["soft"]};margin:3px 0 12px}}
.row{{display:grid;grid-template-columns:84px 1fr 66px;gap:12px;align-items:center;height:31px;font-size:17px;color:{t["soft"]}}}
.track{{height:12px;border-radius:4px;background:{t["track"]};overflow:hidden}}.track i{{display:block;height:100%;border-radius:0 4px 4px 0;background:{t["rest"]}}}
.row b{{text-align:right;font-weight:500;font-variant-numeric:tabular-nums}}.glide{{color:{t["ink"]};font-weight:700}}.glide b{{font-weight:700}}.glide i{{background:{t["glide"]}}}.glide .track{{height:16px}}
.tall{{display:flex;flex-direction:column}}.tall .row{{flex:1;grid-template-columns:116px 1fr 50px}}
footer{{font-size:15px;color:{t["soft"]};padding:16px 6px 0}}</style>
<header>{icon()}<div><h1>Glide</h1><p>Say it, and your Mac does it.</p></div></header>
<main><div class="col">{left}</div>{right}</main><footer>{NOTE}</footer>'''


async def main():
    (DOCS / "icon.svg").write_text(icon() + "\n")
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome")
        for name, theme in THEMES.items():
            tab = await browser.new_page(viewport=dict(width=1040, height=400), device_scale_factor=2)
            await tab.set_content(page(theme))
            await tab.screenshot(path=str(DOCS / f"results-{name}.png"), full_page=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Glide.iconset"
            folder.mkdir()
            for size in (16, 32, 128, 256, 512):
                for scale in (1, 2):
                    px = size * scale
                    tab = await browser.new_page(viewport=dict(width=px, height=px))
                    await tab.set_content(f'<style>*{{margin:0}}svg{{display:block;width:{px}px;height:{px}px}}</style>' + icon(small=px <= 32))
                    await tab.screenshot(path=str(folder / f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"), omit_background=True)
                    await tab.close()
            subprocess.run(["iconutil", "-c", "icns", str(folder), "-o", str(ICNS)], check=True)
            shutil.copyfile(folder / "icon_512x512@2x.png", DOCS / "icon.png")
        await browser.close()


asyncio.run(main())
