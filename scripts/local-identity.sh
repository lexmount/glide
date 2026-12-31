#!/bin/sh
# Print the SHA-1 of a stable, self-signed code signing identity and the
# keychain it lives in ("<sha1> <keychain>"), creating it on first use.
# Adapted from Freefall's app/scripts/local-identity.sh (MIT, see THIRD_PARTY_NOTICES).
#
# Why: an ad-hoc signature changes with every build, and macOS ties
# Accessibility, Screen Recording and Microphone grants to it, so each rebuild
# would silently drop them. Signed with a fixed certificate, grants survive.
#
# The identity lives in its own keychain, never leaves this Mac and is not a
# Developer ID: builds signed with it run only here. A Mac that already has
# Freefall's identity keeps using it, so existing grants stay valid.
# Remove Glide's with:
#   security delete-keychain ~/Library/Keychains/glide-signing.keychain-db
#   rm "$HOME/Library/Application Support/Glide/signing-keychain.pass"
set -eu

find_id() {  # name keychain passfile
  [ -f "$2" ] && [ -f "$3" ] || return 1
  security unlock-keychain -p "$(cat "$3")" "$2"
  id="$(security find-certificate -c "$1" -Z "$2" 2>/dev/null | awk 'index($0, "SHA-1") > 0 {print $3; exit}')"
  [ -n "$id" ] && echo "$id $2"
}

find_id "Freefall Local Signing" "$HOME/Library/Keychains/freefall-signing.keychain-db" \
  "$HOME/Library/Application Support/Freefall/signing-keychain.pass" && exit 0

NAME="Glide Local Signing"
KC="$HOME/Library/Keychains/glide-signing.keychain-db"
SUPPORT="$HOME/Library/Application Support/Glide"
PASSFILE="$SUPPORT/signing-keychain.pass"
find_id "$NAME" "$KC" "$PASSFILE" && exit 0
[ ! -f "$KC" ] || { echo "error: $KC exists but its password file or identity is missing; delete it to start over" >&2; exit 1; }

command -v openssl >/dev/null 2>&1 || { echo "error: openssl is needed to create the local signing identity" >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/cs.cnf" <<EOF
[req]
distinguished_name=dn
x509_extensions=ext
prompt=no
[dn]
CN=$NAME
[ext]
basicConstraints=critical,CA:false
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,codeSigning
EOF
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$WORK/cs.cnf" \
  -keyout "$WORK/key.pem" -out "$WORK/cert.pem" 2>/dev/null
P12PASS="$(openssl rand -hex 16)"
# OpenSSL 3 needs -legacy for a PKCS#12 that `security import` can read; LibreSSL has no such flag.
openssl pkcs12 -export -legacy -inkey "$WORK/key.pem" -in "$WORK/cert.pem" -name "$NAME" \
    -out "$WORK/id.p12" -passout "pass:$P12PASS" 2>/dev/null \
  || openssl pkcs12 -export -inkey "$WORK/key.pem" -in "$WORK/cert.pem" -name "$NAME" \
    -out "$WORK/id.p12" -passout "pass:$P12PASS"

mkdir -p "$SUPPORT"
( umask 077; openssl rand -hex 24 > "$PASSFILE" )
KCPASS="$(cat "$PASSFILE")"
security create-keychain -p "$KCPASS" "$KC"
security set-keychain-settings "$KC"  # no auto-lock timeout
security unlock-keychain -p "$KCPASS" "$KC"
security import "$WORK/id.p12" -k "$KC" -P "$P12PASS" -T /usr/bin/codesign >/dev/null
# Let codesign use the key without a dialog.
security set-key-partition-list -S apple-tool:,apple: -s -k "$KCPASS" "$KC" >/dev/null
echo "    created the local signing identity \"$NAME\" in $KC" >&2
find_id "$NAME" "$KC" "$PASSFILE"
