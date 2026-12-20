#!/usr/bin/env bash
# Camera-space checks and an RGB proof for the hosted Ubuntu workers.
set -euo pipefail
exe="$1"
scene="$2"
cast="$3"
before="$4"
out="$5"
shift 5
mkdir "$out"
args=("$scene" --cache "$cast" --nex "$exe" -o lens "$@")
mode=--cornea
negative=()
if [[ "${WET:-0}" == 1 ]]; then
  mode=--wet
  negative=(--cornea)
fi
python3 tests/lumen_cornea.py "$exe" > "$out/geometry.json"
/usr/bin/time -v ./ojos "${args[@]}" "$mode" --pause 43 > "$out/hold.json"
cp lens/turn/progress.json "$out/checkpoint.json"
sha256sum lens/turn/frame_*.png > "$out/prefix.sha256"
test "$(wc -l < "$out/prefix.sha256")" -eq 43
if ./ojos "${args[@]}" "${negative[@]}" --resume 2> "$out/negative.log"; then exit 1; fi
grep -F 'changed resume request' "$out/negative.log"
cmp "$out/checkpoint.json" lens/turn/progress.json
/usr/bin/time -v ./ojos "${args[@]}" "$mode" --resume > "$out/done.json"
sha256sum -c "$out/prefix.sha256"
ctrl="$scene/scene/control"
python3 tests/lumen_eyes.py "$exe" --job lens "$ctrl" "$scene/turn" --checkpoint "$out/checkpoint.json"
python3 tests/lumen_cornea.py "$exe" --job "$ctrl" "$cast" "$before/turn" lens/turn --checkpoint "$out/checkpoint.json" | tee "$out/audit.json"
python3 tests/lumen_disk.py "$exe" "$ctrl" "$cast" "$before/turn" lens/turn > "$out/disks.json"
python3 tests/lumen_disk.py "$exe" "$ctrl" "$cast" "$before/turn" lens/turn --delivery > "$out/disks-video.json"
python3 tools/lumen/print_audio.py lens/kit > "$out/audio.json"
python3 tools/lumen/print_audio.py lens/kit --verify > "$out/read.json"
cmp "$out/audio.json" "$out/read.json"
cp -R lens/kit "$out/"
python3 tests/lumen_rgb.py lens/turn "$out/turn" --base "$before/turn" --write > "$out/rgb.json"
cp lens/turn/frame_{000,061,158,169,170,182,194}.png "$out/turn/"
