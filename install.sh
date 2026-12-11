#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$(uname -s):$(uname -m)" in
  Darwin:arm64) BIN=nex-darwin-arm64 ;;
  Linux:x86_64) BIN=nex-linux-amd64 ;;
  *) echo 'Unsupported platform: use source build with Go 1.23+' >&2; exit 1 ;;
esac
DEST="$HOME/.local/bin"
BASE="$HOME/.local/share/nex"
DATA="$BASE/0.0.18"
mkdir -p "$DEST" "$BASE"
TMP=$(mktemp "$DEST/.nex.XXXXXX")
STAGE=$(mktemp -d "$BASE/.stage.XXXXXX")
trap 'rm -f "$TMP"; rm -rf "$STAGE"' EXIT HUP INT TERM
cp "$ROOT/bin/$BIN" "$TMP"
chmod 755 "$TMP"
if [ "$(uname -s)" = Darwin ]; then codesign --verify --strict "$TMP" || { echo 'Signature verification failed; rebuild locally or authorize this exact executable after review.' >&2; exit 1; }; fi
NEX_NO_UPDATE=1 "$TMP" version
NEX_NO_UPDATE=1 "$TMP" run "$ROOT/tests/i64.nex"
cp -R "$ROOT/examples" "$ROOT/lib" "$ROOT/tests" "$ROOT/core" "$ROOT/docs" "$ROOT/assets" "$ROOT/tools" "$STAGE/"
if [ -e "$DATA" ]; then diff -qr "$STAGE" "$DATA" || { echo 'Existing version files differ; move them aside before reinstalling.' >&2; exit 1; }; else mv "$STAGE" "$DATA"; fi
if [ -f "$DEST/nex" ]; then cp "$DEST/nex" "$DEST/nex.previous"; fi
mv -f "$TMP" "$DEST/nex"
printf '\nInstalled: %s/nex\nExamples: %s/examples\nGuide: %s/docs/LAB.md\n' "$DEST" "$DATA" "$DATA"
printf 'Start learning: nex repl, then :learn or :learn es.\n'
printf 'For this shell: export PATH="$HOME/.local/bin:$PATH"\n'
printf 'Automatic updates require a trusted release URL and public key (see docs/RELEASE.md).\n'
