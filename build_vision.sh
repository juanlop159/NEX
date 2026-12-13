#!/bin/sh
# Optional research host only. Never replace the portable reference build.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
[ "$(uname -s):$(uname -m)" = Darwin:arm64 ] || { echo 'Vision needs Apple Silicon and Accelerate' >&2; exit 1; }
mkdir -p bin
target=bin/nex-vision-darwin-arm64
tmp=$(mktemp bin/.vision.XXXXXX)
trap 'rm -f "$tmp"' EXIT HUP INT TERM
CGO_ENABLED=1 go build -trimpath -tags nexvision -o "$tmp" ./cmd/nex
codesign --verify --strict "$tmp"
NEX_NO_UPDATE=1 "$tmp" version
NEX_NO_UPDATE=1 "$tmp" run tests/i64.nex
mv -f "$tmp" "$target"
printf 'Built %s\n' "$target"
