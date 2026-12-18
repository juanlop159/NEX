#!/bin/sh
# Supply text as data. Never execute generated shell or NEX source.
set -eu
if [ "$#" != 4 ]; then
  echo 'Usage: sh orbit.sh plan|render WIDTH SEED "brief"' >&2
  exit 2
fi
case "$1" in plan) plan=1;; render) plan=0;; *) exit 2;; esac
case "$2" in ''|0*|*[!0-9]*) exit 2;; esac
case "$3" in ''|0*|*[!0-9]*) exit 2;; esac
[ "${#2}" -le 4 ] && [ "${#3}" -le 7 ] || exit 2
[ "$2" -ge 160 ] && [ "$2" -le 1280 ] && [ $(($2 % 16)) -eq 0 ] && [ "$3" -le 1000000 ] || exit 2
dir=$(mktemp -d ./shot.XXXXXXXX)
echo "Job $dir" >&2
mkdir -p "$dir/lib" "$dir/examples/creator"
cp lib/iris.nex lib/iris_brief.nex lib/orbit.nex lib/film_meter.nex "$dir/lib/"
cp examples/creator/orbit.nex "$dir/examples/creator/"
cd "$dir"
printf '%s' "$4" > prompt.txt
sh ../nex run examples/creator/orbit.nex "$2" "$3" "$plan" >&2
if [ "$plan" = 0 ] && [ -f resonance.wav ]; then
  sh ../nex movie . 24 48 scene.avi >&2
fi
printf '{"job":"%s","plan":' "$dir"
cat plan.json
printf '}\n'
