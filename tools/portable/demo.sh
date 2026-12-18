#!/bin/sh
set -eu
mode=${1:-still}
width=${2:-320}
case "$mode" in
  still) count=1 ;;
  clip) count=48 ;;
  *) echo "Usage: sh demo.sh still|clip [width]" >&2; exit 2 ;;
esac
# Each run owns its source copy and its outputs.
dir=$(mktemp -d ./job.XXXXXXXX)
cp -R lib examples "$dir/"
echo "Job $dir" >&2
cd "$dir"
sh ../nex run examples/creator/eclipse.nex "$width" "$count"
if [ "$count" = 48 ]; then
  sh ../nex movie . 24 48 eclipse.avi >&2
  printf '{"job":"%s","video":"eclipse.avi","audio":"resonance.wav","frames":48,"fps":24}\n' "$dir"
else
  printf '{"job":"%s","image":"frame_000.png"}\n' "$dir"
fi
