#!/bin/sh
# Build Glide for Windows: a folder with the app, its own Python and the brain, zipped.
# Runs on a Mac or Linux; nothing has to be installed on the PC it goes to.
#
#   scripts/package-win.sh [--arm64]                    no keys inside; the user adds glide.conf
#   scripts/package-win.sh [--arm64] --conf glide.conf  with this conf inside, for colleagues
#   scripts/package-win.sh [--arm64] --trial trial.conf with this conf inside, for people outside
#
# Anyone who has a package with a conf inside can read the keys in it. The one made with
# --conf is named Internal and must never leave the company. Give --trial only keys with a
# spending limit; it is refused if it needs a private network.
#
# Glide.exe is the only file to sign (Python's own files are signed by its makers). To
# pack one that was signed elsewhere: GLIDE_SIGNED_EXE=path/to/Glide.exe scripts/package-win.sh
# Without a signature SmartScreen warns at the first start.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; ARCH=x64; PYARCH=amd64; WHEELS=x86_64-pc-windows-msvc; CONF=""; KIND=""; PYV=3.13.8
[ "${1:-}" != --arm64 ] || { ARCH=arm64; PYARCH=arm64; WHEELS=aarch64-pc-windows-msvc; shift; }
case "${1:-}" in --conf) KIND=-Internal ;; --trial) KIND=-Trial ;; esac
if [ -n "$KIND" ]; then CONF="$2"; [ -f "$CONF" ] || { echo "no such file: $CONF" >&2; exit 1; }; fi
DOTNET="${DOTNET:-dotnet}"; for t in "$DOTNET" uv curl zip; do command -v "$t" >/dev/null || { echo "$t is needed" >&2; exit 1; }; done
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
mkdir -p "$ROOT/dist" "$ROOT/win/build"; STAGE="$(mktemp -d "$ROOT/win/build/zip.XXXXXX")"; trap 'rm -rf "${STAGE:?}"' EXIT; APP="$STAGE/Glide"
if [ "$KIND" = -Trial ]; then
  mkdir "$STAGE/home"
  HOME="$STAGE/home" GLIDE_BUNDLED_CONF="$CONF" PYTHONPATH="$ROOT/brain" UV_CACHE_DIR="$(uv cache dir)" UV_PYTHON_INSTALL_DIR="$(uv python dir)" \
    uv run -q --no-project --python 3.13 --with httpx==0.28.1 --with websockets==15.0.1 python -B "$ROOT/scripts/public-hosts.py"
fi
"$DOTNET" publish "$ROOT/win/Glide.csproj" -c Release -r "win-$ARCH" --self-contained -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:DebugType=none -o "$APP" >"$STAGE/log" 2>&1 || { grep -E 'error' "$STAGE/log" | sort -u; exit 1; }
if [ -n "${GLIDE_SIGNED_EXE:-}" ]; then cp "$GLIDE_SIGNED_EXE" "$APP/Glide.exe"; fi
PY="$ROOT/win/build/python-$PYV-$PYARCH.zip"
[ -f "$PY" ] || curl -fsSL -o "$PY" "https://www.python.org/ftp/python/$PYV/python-$PYV-embed-$PYARCH.zip"
mkdir -p "$APP/python" "$APP/brain"; unzip -q "$PY" -d "$APP/python"; echo '../brain' >> "$(ls "$APP"/python/python*._pth)"
uv pip install -q --python-platform "$WHEELS" --python-version 3.13 --only-binary :all: --target "$APP/brain" httpx==0.28.1 websockets==15.0.1
rm -rf "$APP/brain/bin" "$APP/brain/.lock"; mkdir "$APP/brain/glide_brain"; cp "$ROOT"/brain/glide_brain/*.py "$APP/brain/glide_brain/"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES" "$ROOT/glide.conf.example" "$APP/"
[ -z "$CONF" ] || cp "$CONF" "$APP/brain/glide.conf"
if grep -rq "$HOME" "$APP"; then echo "error: paths of this computer are left in the app:" >&2; grep -rl "$HOME" "$APP" >&2; exit 1; fi
VERSION="$(sed -n 's/.*<Version>\(.*\)<.*/\1/p' "$ROOT/win/Glide.csproj")"; OUT="$ROOT/dist/Glide-$VERSION-Windows$KIND-$ARCH.zip"; rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" Glide); [ -z "$CONF" ] || chmod 600 "$OUT"
(cd "$ROOT/dist" && shasum -a 256 "$(basename "$OUT")" > "$OUT.sha256"); echo "$OUT ($(du -h "$OUT" | cut -f1 | tr -d ' '))"
