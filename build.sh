#!/bin/sh
# Maintainer build, not an end-user dependency.
set -eu
cd "$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
command -v go >/dev/null 2>&1 || { echo 'Install Go 1.23+ from https://go.dev/dl/ to build NEX from source.' >&2; exit 1; }
case "$(uname -s):$(uname -m)" in
  Darwin:arm64) target=darwin-arm64 ;;
  Linux:x86_64) target=linux-amd64 ;;
  Linux:aarch64|Linux:arm64) target=linux-arm64 ;;
  *) echo 'Unsupported platform for this preview.' >&2; exit 1 ;;
esac
# Explicit portable scene arithmetic. Plain builds retain the Go defaults.
case "$#:${1-}" in
  0:) ;;
  1:--scene) set -- -tags=nexscene ;;
  *) echo 'Usage: sh build.sh [--scene]' >&2; exit 2 ;;
esac
mkdir -p bin
TMP=$(mktemp "bin/.nex-build.XXXXXX")
trap 'rm -f "$TMP"' EXIT HUP INT TERM
CGO_ENABLED=0 go build "$@" -trimpath -o "$TMP" ./cmd/nex
if [ "$(uname -s)" = Darwin ]; then
  /usr/bin/codesign --verify --strict "$TMP"
fi
NEX_NO_UPDATE=1 "$TMP" version
NEX_NO_UPDATE=1 "$TMP" run tests/i64.nex
mv -f "$TMP" "bin/nex-$target"
printf 'Built bin/nex-%s\n' "$target"
