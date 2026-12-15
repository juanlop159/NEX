#!/bin/sh
# Maintainer/alpha build, opt-in only. Does not replace the default host.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
command -v go >/dev/null 2>&1 || { echo 'Go 1.23+ required to build the portable Vision host.' >&2; exit 1; }
case "$(uname -s):$(uname -m)" in
  Darwin:arm64) platform=darwin-arm64 ;;
  Linux:x86_64) platform=linux-amd64 ;;
  *) echo 'Unsupported alpha platform.' >&2; exit 1 ;;
esac
mkdir -p bin
target="bin/nex-vision-portable-$platform"
tmp=$(mktemp bin/.vision-portable.XXXXXX)
trap 'rm -f "$tmp"' EXIT HUP INT TERM
CGO_ENABLED=0 go build -trimpath -tags nexvisionportable -o "$tmp" ./cmd/nex
if [ "$(uname -s)" = Darwin ]; then
  codesign --verify --strict "$tmp"
fi
NEX_NO_UPDATE=1 "$tmp" version
NEX_NO_UPDATE=1 "$tmp" run tests/i64.nex
NEX_NO_UPDATE=1 "$tmp" run tools/vision_capabilities.nex
mv -f "$tmp" "$target"
printf 'Built %s\n' "$target"
