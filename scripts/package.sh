#!/bin/sh
# Build a Glide that runs by itself: the app with its own Python and brain, in a
# disk image. Nothing has to be installed on the Mac it goes to (Apple silicon).
#
#   scripts/package.sh                    no keys inside; the user adds glide.conf
#   scripts/package.sh --conf glide.conf  with this conf inside, for colleagues
#   scripts/package.sh --trial trial.conf with this conf inside, for people outside
#
# Anyone who has an image with a conf inside can read the keys in it. The one made
# with --conf is named Internal and must never leave the company. Give --trial only
# keys with a spending limit; it is refused if it needs a private network.
#
# With a Developer ID certificate (scripts/release-identity.sh) the app is signed with
# it, and notarized if there are credentials for that. Notarizing uploads the image to
# Apple, so one with a conf inside is only notarized with GLIDE_NOTARIZE=1. Without a
# certificate the app is signed with the local identity.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONF=""; KIND=""
case "${1:-}" in --conf) KIND=Internal ;; --trial) KIND=Trial ;; esac
if [ -n "$KIND" ]; then
  CONF="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
  [ -f "$CONF" ] || { echo "no such file: $CONF" >&2; exit 1; }
fi
command -v uv >/dev/null || { echo "uv is needed: brew install uv" >&2; exit 1; }

BUILD="$ROOT/app/build"; OUT="$ROOT/dist"; PYV=3.13
"$ROOT/scripts/build-app.sh"
# A new folder each time, under app/build (which is not in git).
STAGE="$(mktemp -d "$BUILD/dmg.XXXXXX")"
trap 'rm -rf "${STAGE:?}"' EXIT
mkdir -p "$OUT"
APP="$STAGE/image/Glide.app"; OWN="$APP/Contents/Resources/brain"; PY="$OWN/python"; LIB="$PY/lib/python$PYV"
mkdir -p "$STAGE/image"
ditto "$BUILD/Glide.app" "$APP"
mkdir -p "$OWN"

# A relocatable Python, copied without what the brain never uses.
uv python install -q --no-bin --install-dir "$BUILD/python" "$PYV"
FROM="$(cd "$BUILD/python"/cpython-$PYV.*-macos-*/ && pwd -P)"
rsync -a --exclude '__pycache__' --exclude '/include' --exclude '/share' --exclude '/lib/tcl*' --exclude '/lib/tk*' \
  --exclude '/lib/itcl*' --exclude '/lib/thread*' --exclude '/lib/libtcl*' --exclude '/lib/libtk*' --exclude '/lib/pkgconfig' \
  --exclude "/lib/python$PYV/test" --exclude "/lib/python$PYV/idlelib" --exclude "/lib/python$PYV/tkinter" \
  --exclude "/lib/python$PYV/turtledemo" --exclude "/lib/python$PYV/ensurepip" --exclude "/lib/python$PYV/config-*" \
  --exclude "/lib/python$PYV/site-packages/*" --exclude '_tkinter*' --exclude '_test*.so' --exclude 'EXTERNALLY-MANAGED' \
  --exclude '/bin/*-config' --exclude '/bin/pip*' --exclude '/bin/idle*' --exclude '/bin/pydoc*' "$FROM/" "$PY/"
# The brain is copied out first: building it in place would leave files in the repository.
mkdir -p "$STAGE/src"
rsync -a --exclude '.venv' --exclude '__pycache__' --exclude '*.egg-info' "$ROOT/brain/" "$STAGE/src/"
uv pip install -q --python "$BUILD/python/$(basename "$FROM")/bin/python3" --target "$LIB/site-packages" "$STAGE/src[vision]"
# Nothing of the Mac it was built on: command line scripts and notes of where things were.
rm -rf "${LIB:?}/site-packages/bin"
find "$LIB/site-packages" -name direct_url.json -delete
strip -S -x "$APP/Contents/MacOS/Glide" 2>/dev/null
install_name_tool -id "@rpath/libpython$PYV.dylib" "$PY/lib/libpython$PYV.dylib" 2>/dev/null
"$PY/bin/python3" - "$LIB" "$BUILD/python/$(basename "$FROM")" <<'PY'
import glob, pathlib, sys
lib_dir, old_prefix = sys.argv[1], sys.argv[2]
for path_str in glob.glob(lib_dir + "/_sysconfigdata_*.py"):
    p = pathlib.Path(path_str)
    txt = p.read_text(encoding="utf-8")
    p.write_text(txt.replace(old_prefix, "/python"), encoding="utf-8")
PY
"$PY/bin/python3" -m compileall -q -f -s "$STAGE/image" -p / --invalidation-mode unchecked-hash "$LIB" >/dev/null
[ -z "$CONF" ] || install -m 644 "$CONF" "$OWN/glide.conf"

# Sign from the inside out: every binary first, then the app around them.
STAMP=none; RELEASE=""
if SIGN="$("$ROOT/scripts/release-identity.sh")"; then STAMP=""; RELEASE=1; ID="${SIGN%% *}"; KC="${SIGN#* }"
elif SIGN="$("$ROOT/scripts/local-identity.sh")"; then ID="${SIGN%% *}"; KC="${SIGN#* }"; else ID=-; KC=""; fi
if [ -n "$KC" ]; then
  RAW_OLD="$(security list-keychains -d user)"
  OLD="$(printf '%s\n' "$RAW_OLD" | tr -d '"' | tr '\n' ' ')"
  trap 'security list-keychains -d user -s $OLD; rm -rf "${STAGE:?}"' EXIT
  security list-keychains -d user -s $OLD "$KC"
fi
sign() { codesign --force --options runtime --timestamp${STAMP:+=$STAMP} ${KC:+--keychain "$KC"} --sign "$ID" "$@"; }
find "$OWN" -type f \( -name '*.so' -o -name '*.dylib' \) > "$STAGE/libs"
while read -r f; do sign "$f" 2>/dev/null || sign "$f"; done < "$STAGE/libs"  # (Apple's clock is not always reachable)
if grep -rFq "$HOME" "$APP"; then echo "error: paths of this Mac are left in the app:" >&2; grep -rFl "$HOME" "$APP" >&2; exit 1; fi
sign --entitlements "$ROOT/app/Resources/Python.entitlements" "$PY/bin/python$PYV" 2>/dev/null
sign --entitlements "$ROOT/app/Resources/Glide.entitlements" "$APP" 2>/dev/null
codesign --verify --strict --deep "$APP"

VERSION="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$APP/Contents/Info.plist")"
if [ "$KIND" = Trial ]; then
  mkdir "$STAGE/home"
  env -i HOME="$STAGE/home" PATH=/usr/bin:/bin GLIDE_BUNDLED_CONF="$OWN/glide.conf" "$PY/bin/python3" -B "$ROOT/scripts/public-hosts.py"
fi
NAME="Glide-$VERSION${KIND:+-$KIND}-arm64"
# The window says all there is to know: drag Glide to Applications (scripts/dmg-background.swift).
rm -f "$OUT/$NAME.dmg"
uv run -q --no-project --python "$PYV" --with dmgbuild==1.6.5 dmgbuild -s "$ROOT/scripts/dmg-settings.py" \
  -D app="$APP" -D background="$ROOT/app/Resources/dmg-background.tiff" Glide "$OUT/$NAME.dmg" >/dev/null
notary_ready() {  # (Apple does not always answer the first time)
  for _ in 1 2 3; do
    xcrun notarytool history --keychain-profile glide-notary --keychain "$KC" >"$STAGE/history" 2>&1 && return 0
    sleep 3
  done
  return 1
}
if [ -n "$RELEASE" ]; then
  sign "$OUT/$NAME.dmg" 2>/dev/null
  if [ -n "$KIND" ] && [ "${GLIDE_NOTARIZE:-}" != 1 ]; then
    echo "note: signed, not notarized: that would send the keys inside to Apple (GLIDE_NOTARIZE=1 does it)" >&2
  elif notary_ready; then
    NOTARY_RC=0
    xcrun notarytool submit "$OUT/$NAME.dmg" --keychain-profile glide-notary --keychain "$KC" --wait >"$STAGE/notary" 2>&1 || NOTARY_RC=$?
    cat "$STAGE/notary"
    if [ "$NOTARY_RC" -ne 0 ]; then
      echo "error: notarytool submit failed with exit $NOTARY_RC" >&2
      exit "$NOTARY_RC"
    fi
    grep -Fq 'status: Accepted' "$STAGE/notary" || { echo "error: Apple did not accept it; see: xcrun notarytool log ID --keychain-profile glide-notary" >&2; exit 1; }
    xcrun stapler staple -q "$OUT/$NAME.dmg"
    spctl -a -t open --context context:primary-signature "$OUT/$NAME.dmg"
  else
    echo "warning: signed but not notarized, a downloaded copy still needs Open Anyway: $(tail -1 "$STAGE/history")" >&2
  fi
fi
[ -z "$CONF" ] || chmod 600 "$OUT/$NAME.dmg"
( cd "$OUT" && shasum -a 256 "$NAME.dmg" > "$NAME.dmg.sha256" )
echo "$OUT/$NAME.dmg ($(du -h "$OUT/$NAME.dmg" | cut -f1 | tr -d ' '))"
