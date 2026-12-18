#!/bin/sh
# Build Glide.app and sign it with the stable local identity (the one Freefall's
# make app created), so macOS keeps its permissions across rebuilds.
set -eu
cd "$(dirname "$0")/../app"
swift build -c release 2>&1 | grep -E "error|warning: unre|Compiling|Build complete" | grep -v "^\[" || true
BIN="$(swift build -c release --show-bin-path)"
APP=build/Glide.app
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/Glide" "$APP/Contents/MacOS/Glide"
cp Resources/Info.plist "$APP/Contents/Info.plist"
KC="$HOME/Library/Keychains/freefall-signing.keychain-db"
PASS="$HOME/Library/Application Support/Freefall/signing-keychain.pass"
if [ -f "$KC" ] && [ -f "$PASS" ]; then
  security unlock-keychain -p "$(cat "$PASS")" "$KC"
  ID="$(security find-certificate -c "Freefall Local Signing" -Z "$KC" | awk '/SHA-1/{print $3; exit}')"
  OLD="$(security list-keychains -d user | tr -d '"' | tr '\n' ' ')"
  trap 'security list-keychains -d user -s $OLD' EXIT
  security list-keychains -d user -s $OLD "$KC"
  codesign --force --options runtime --timestamp=none --entitlements Resources/Glide.entitlements --keychain "$KC" --sign "$ID" "$APP"
else
  codesign --force --options runtime --entitlements Resources/Glide.entitlements --sign - "$APP"
fi
codesign --verify --strict "$APP"
codesign -d -r- "$APP" 2>&1 | tail -1
