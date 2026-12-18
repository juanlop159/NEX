#!/bin/sh
# CLI for agents. All five decisions are explicit to avoid silent substitutions.
set -eu
if [ "$#" != 5 ]; then
  echo "Usage: sh iris.sh still|clip WIDTH SEED teal|amber contract|expand" >&2
  exit 2
fi
case "$1" in still) count=1;; clip) count=48;; *) exit 2;; esac
case "$2" in ''|0*|*[!0-9]*) exit 2;; esac
case "$3" in ''|0*|*[!0-9]*) exit 2;; esac
[ "${#2}" -le 4 ] && [ "${#3}" -le 7 ] || exit 2
[ "$2" -ge 160 ] && [ "$2" -le 1536 ] && [ $(($2 % 16)) -eq 0 ] && [ "$3" -le 1000000 ] || exit 2
case "$4" in teal) warm=0;; amber) warm=1;; *) exit 2;; esac
case "$5" in contract) reverse=0;; expand) reverse=1;; *) exit 2;; esac
dir=$(mktemp -d ./iris.XXXXXXXX)
echo "Job $dir" >&2
mkdir -p "$dir/lib" "$dir/examples/creator"
cp lib/iris.nex "$dir/lib/"
cp examples/creator/iris.nex "$dir/examples/creator/"
cd "$dir"
sh ../nex run examples/creator/iris.nex "$2" "$count" "$3" "$warm" "$reverse"
if [ "$count" = 48 ]; then
  sh ../nex movie . 24 48 iris.avi >&2
fi
printf '{"job":"%s","frames":%s,"width":%s,"seed":%s,"palette":"%s","motion":"%s"}\n' "$dir" "$count" "$2" "$3" "$4" "$5" > brief.json
cat brief.json
