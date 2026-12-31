#!/bin/sh
# Print the SHA-1 of the Developer ID certificate for releases and its keychain
# ("<sha1> <keychain>"), or fail if this Mac has none.
#
# To set it up, with the certificate exported as developer_id.p12:
#   KC=~/Library/Keychains/glide-release.keychain-db; DIR=~/.config/glide/signing
#   mkdir -p -m 700 $DIR; (umask 077; openssl rand -hex 24 > $DIR/keychain.pass)
#   security create-keychain -p "$(cat $DIR/keychain.pass)" $KC
#   security set-keychain-settings $KC
#   security import developer_id.p12 -k $KC -T /usr/bin/codesign      (asks for its password)
#   security set-key-partition-list -S apple-tool:,apple: -s -k "$(cat $DIR/keychain.pass)" $KC
# For notarization, with an App Store Connect API key:
#   xcrun notarytool store-credentials glide-notary --keychain $KC --key AuthKey.p8 --key-id ID --issuer UUID
# or with an Apple ID and an app-specific password: --apple-id MAIL --team-id TEAM (asks for the password).
set -eu
KC="${GLIDE_RELEASE_KEYCHAIN:-$HOME/Library/Keychains/glide-release.keychain-db}"
PASS="$HOME/.config/glide/signing/keychain.pass"
[ -f "$KC" ] && [ -f "$PASS" ] || exit 1
security unlock-keychain -p "$(cat "$PASS")" "$KC"
ID="$(security find-certificate -c "Developer ID Application" -Z "$KC" 2>/dev/null | awk 'index($0, "SHA-1") > 0 {print $3; exit}')"
[ -n "$ID" ] && echo "$ID $KC"
