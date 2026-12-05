#!/bin/sh
# Reproducible native bootstrap of the NEX seed compiler.
#
#   stage 0  hosted NEX VM runs nexc0.nex on its own source   -> nexc1
#   stage 1  nexc1 (native) compiles the same source           -> nexc2
#   stage 2  nexc2 compiles the same source                    -> nexc3
#
# Success requires nexc1 == nexc2 == nexc3 byte for byte. Stage 0 is the only
# step that uses the hosted VM; stages 1 and 2 run without Go, a C toolchain,
# an assembler or a linker.
#
# Usage: sh bootstrap/bootstrap.sh <macos|linux> <work-dir>
# NEX       hosted nex executable (default: bin/nex-<host>)
# NEX_EXEC  prefix to run generated ARM64 binaries (e.g. qemu-aarch64)
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TARGET=${1:?target: macos or linux}
OUT=${2:?work directory}
case "$TARGET" in macos|linux) ;; *) echo "target must be macos or linux" >&2; exit 2;; esac
if [ -z "${NEX:-}" ]; then
  case "$(uname -s):$(uname -m)" in
    Darwin:arm64) NEX="$ROOT/bin/nex-darwin-arm64" ;;
    Linux:x86_64) NEX="$ROOT/bin/nex-linux-amd64" ;;
    Linux:aarch64) NEX="$ROOT/bin/nex-linux-arm64" ;;
    *) echo "set NEX to a hosted nex executable" >&2; exit 2 ;;
  esac
fi
RUN=${NEX_EXEC:-}
SRC="$ROOT/bootstrap/nexc0.nex $ROOT/bootstrap/rt_native.nex $ROOT/bootstrap/main.nex"
mkdir -p "$OUT"
cd "$OUT"
rm -f nexc1 nexc2 nexc3

{ echo nexc0; echo "$TARGET"; echo nexc1; for f in $SRC; do echo "$f"; done; } > nexc0.args
start=$(date +%s)
NEX_NO_UPDATE=1 "$NEX" run "$ROOT/bootstrap/stage0.nex"
chmod +x nexc1
echo "stage 0 (hosted VM): $(( $(date +%s) - start ))s"

# shellcheck disable=SC2086
$RUN ./nexc1 "$TARGET" nexc2 $SRC
# shellcheck disable=SC2086
$RUN ./nexc2 "$TARGET" nexc3 $SRC

if command -v shasum >/dev/null 2>&1; then SUM="shasum -a 256"; else SUM=sha256sum; fi
$SUM nexc1 nexc2 nexc3
cmp nexc1 nexc2
cmp nexc2 nexc3
echo "PASS native self-compilation fixed point ($TARGET): nexc1 = nexc2 = nexc3"
