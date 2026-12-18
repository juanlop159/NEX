#!/bin/sh
# Supply text as data. Never execute generated shell or NEX source.
set -eu
if [ "$#" != 3 ] && [ "$#" != 4 ]; then
  echo 'Usage: sh atelier.sh plan|render WIDTH "brief" [SEED]' >&2
  exit 2
fi
case "$1" in plan) plan=1;; render) plan=0;; *) exit 2;; esac
case "$2" in ''|0*|*[!0-9]*) exit 2;; esac
[ "${#2}" -le 4 ] || exit 2
[ "$2" -ge 160 ] && [ "$2" -le 1280 ] && [ $(($2 % 16)) -eq 0 ] || exit 2
seed=${4-17}
case "$seed" in ''|*[!0-9]*|0?*) exit 2;; esac
[ "${#seed}" -le 3 ] && [ "$seed" -le 360 ] || exit 2
dir=$(mktemp -d ./shot.XXXXXXXX)
echo "Job $dir" >&2
mkdir -p "$dir/lib" "$dir/examples/creator"
cp lib/iris_brief.nex lib/atelier.nex lib/atelier_brief.nex "$dir/lib/"
cp examples/creator/atelier.nex "$dir/examples/creator/"
cd "$dir"
printf '%s' "$3" > prompt.txt
sh ../nex run examples/creator/atelier.nex "$2" "$plan" "$seed" >&2
if [ "$plan" = 0 ] && [ -f resonance.wav ]; then
  sh ../nex movie . 24 48 scene.avi >&2
fi
printf '{"job":"%s","plan":' "$dir"
cat plan.json
printf '}\n'
