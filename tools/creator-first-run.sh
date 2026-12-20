#!/bin/sh
# Run an isolated, no-model-weight, no-install creator smoke on reviewed source.
set -eu
[ "$#" -eq 2 ] || { echo "Usage: sh tools/creator-first-run.sh /absolute/path/to/nex /new/output-directory" >&2; exit 2; }
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "$1" in /*) NEX=$1 ;; *) echo "Use an absolute executable path." >&2; exit 2 ;; esac
case "$2" in /*) OUT=$2 ;; *) echo "Use an absolute output path." >&2; exit 2 ;; esac
[ -x "$NEX" ] && [ -f "$NEX" ] || { echo "NEX executable not found." >&2; exit 2; }
# mkdir must fail on any existing directory; never overwrite user data.
mkdir -- "$OUT"
cd -- "$OUT"
export NEX_NO_UPDATE=1
"$NEX" version > version.txt
"$NEX" run "$ROOT/tests/i64.nex" > numeric-smoke.txt
"$NEX" run "$ROOT/examples/aurora.nex" 64 40 > image.log
test -s aurora.png
cp "$ROOT/examples/creator/first-run.json" edit.json
EXPECTED='{"width":64,"height":48,"fps":12,"frames":6,"audio_rate":48000,"format":"avi-mjpeg-pcm"}'
"$NEX" run "$ROOT/tools/creator_render.nex" -1 0 > preflight.json
[ "$(cat preflight.json)" = "$EXPECTED" ] || { echo "Unexpected preflight; stopping." >&2; exit 1; }
"$NEX" run "$ROOT/tools/creator_render.nex" 3 0
test -s preview.png
"$NEX" run "$ROOT/tools/creator_render.nex" 0 0 > render.json
cmp preflight.json render.json
for i in 000 001 002 003 004 005; do test -s "frame_$i.png"; done
cmp preview.png frame_002.png
test -s resonance.wav
"$NEX" movie . 12 6 first-run.avi
test -s first-run.avi
printf '%s\n' 'PASS: no-weight procedural creator smoke (not learned generation)' > SUCCESS.txt
printf 'Completed in %s\n' "$OUT"
