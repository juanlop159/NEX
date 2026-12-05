#!/bin/sh
# Render PLATE 004 from the real toolchain. macOS on Apple Silicon.
#   sh art/sketch/render.sh <work-dir> [draft]
# 1. bootstrap.sh builds the seed compiler three times (nexc1 nexc2 nexc3).
# 2. nexc3 builds nexvm; cycle.sh regenerates compiler, VM and core.json.
# 3. The plate is drawn by nexvm itself (no Go in the drawing step).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT=${1:?work directory}
DRAFT=${2:-0}
mkdir -p "$OUT"
sh "$ROOT/bootstrap/bootstrap.sh" macos "$OUT/boot" >/dev/null
"$OUT/boot/nexc3" macos "$OUT/nexvm" "$ROOT/bootstrap/vm/main.nex"
sh "$ROOT/bootstrap/cycle.sh" macos "$OUT/nexvm" "$OUT/cycle" >/dev/null
cp "$OUT/boot/nexc1" "$OUT/boot/nexc2" "$OUT/boot/nexc3" "$OUT/cycle/"
cp "$OUT/boot/nexc0.args" "$OUT/cycle/nexc0.args"
cd "$OUT/cycle"
"$OUT/nexvm" run "$ROOT/cmd/nex/core.json" "$ROOT/art/sketch/sketch.nex" "$DRAFT"
echo "wrote $OUT/cycle/sketch.png"
