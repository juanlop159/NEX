#!/bin/sh
# Only local input. All results, including attempts, live in the new job.
set -eu
if [ "$#" != 2 ]; then
  echo "Usage: sh sfumato.sh fit reference.jpg | replay study.nxg" >&2
  exit 2
fi
case "$1" in
  fit) fit=1; input=reference.jpg;;
  replay) fit=0; input=study.nxg;;
  *) exit 2;;
esac
case "$2" in -*) exit 2;; esac
test -f "$2"
test "$(wc -c < "$2")" -le 16777216 || exit 2
dir=$(mktemp -d ./study.XXXXXXXX)
echo "Job $dir" >&2
cp "$2" "$dir/$input"
cp examples/creator/sfumato.nex "$dir/"
cd "$dir"
sh ../nex run sfumato.nex "$fit" 7 >&2
sh ../nex run sfumato.nex 0 3 >&2
sh ../nex run sfumato.nex 0 5 >&2
printf '{"job":"%s","source":"%s","passes":[3,5,7]}\n' "$dir" "$input"
