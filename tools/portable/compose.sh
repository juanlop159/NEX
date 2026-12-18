#!/bin/sh
# For trusted, reviewed source only. This launcher is not a sandbox.
set -eu
if [ "$#" != 3 ]; then
  echo 'Usage: sh compose.sh examples/creator/orrery.nex WIDTH 1|48' >&2
  exit 2
fi
case "$1" in -*|*..*) exit 2;; *.nex) ;; *) exit 2;; esac
case "$2" in ''|0*|*[!0-9]*) exit 2;; esac
[ "${#2}" -le 4 ] && [ "$2" -ge 160 ] && [ "$2" -le 1280 ] && [ $(($2 % 16)) -eq 0 ] || exit 2
case "$3" in 1|48) ;; *) exit 2;; esac
dir=$(mktemp -d ./composition.XXXXXXXX)
echo "Job $dir" >&2
mkdir -p "$dir/lib" "$dir/examples/creator"
cp lib/atelier.nex "$dir/lib/"
cp "$1" "$dir/examples/creator/scene.nex"
cd "$dir"
sh ../nex run examples/creator/scene.nex "$2" "$3" >&2
test -s frame_000.png
if [ "$3" = 48 ]; then
  test -s resonance.wav
  sh ../nex movie . 24 48 scene.avi >&2
fi
printf '{"job":"%s","frames":%s}\n' "$dir" "$3"
