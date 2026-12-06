#!/bin/sh
# Render NEX TODAY: frames and sound drawn and synthesised by a NEX program, joined by `nex movie`.
#   sh art/video/render.sh OUTPUT.avi        (from anywhere; needs bin/nex built, about 12 minutes)
# The result is an MJPEG + PCM AVI, 800x450, 24 fps, 40 s. Intermediate files go to a temp directory.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT=${1:?output .avi path}
case "$(uname -s):$(uname -m)" in Darwin:arm64) BIN="$ROOT/bin/nex-darwin-arm64";; Linux:x86_64) BIN="$ROOT/bin/nex-linux-amd64";; *) exit 1;; esac
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT";; esac
# The program reads repository files by relative path, so it runs from the root and moves its output.
cd "$ROOT"
NEX_NO_UPDATE=1 "$BIN" run art/video/nex_today.nex 0
TMP=$(mktemp -d)
mv frame_*.png resonance.wav "$TMP"/
NEX_NO_UPDATE=1 "$BIN" movie "$TMP" 24 960 "$OUT"
rm -rf "$TMP"
echo "wrote $OUT"
