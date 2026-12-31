#!/bin/sh
# Build Glide.app and sign it with a stable local identity (scripts/local-identity.sh),
# so macOS keeps its permissions across rebuilds.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/app"
# Never mask Swift compiler failures: capture output cleanly and fail fast on non-zero exit.
swift build -c release
BIN="$(swift build -c release --show-bin-path)"
APP=build/Glide.app
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/Glide" "$APP/Contents/MacOS/Glide"
cp Resources/Info.plist "$APP/Contents/Info.plist"
cp Resources/Glide.icns "$APP/Contents/Resources/Glide.icns"
cp ../LICENSE ../THIRD_PARTY_NOTICES "$APP/Contents/Resources/"
cp ../glide.conf.example "$APP/Contents/Resources/glide.conf.example"  # to start from, in Settings
if SIGN="$("$ROOT/scripts/local-identity.sh")"; then
  ID="${SIGN%% *}"; KC="${SIGN#* }"
  RAW_OLD="$(security list-keychains -d user)"
  OLD="$(printf '%s\n' "$RAW_OLD" | tr -d '"' | tr '\n' ' ')"
  trap 'security list-keychains -d user -s $OLD' EXIT
  security list-keychains -d user -s $OLD "$KC"
  codesign --force --options runtime --timestamp=none --entitlements Resources/Glide.entitlements --keychain "$KC" --sign "$ID" "$APP"
else
  echo "warning: no local signing identity; ad-hoc signing (permissions reset on every rebuild)" >&2
  codesign --force --options runtime --entitlements Resources/Glide.entitlements --sign - "$APP"
fi
codesign --verify --strict "$APP"
REQ="$(codesign -d -r- "$APP" 2>&1)"
printf '%s\n' "$REQ" | tail -1
