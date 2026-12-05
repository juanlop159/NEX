#!/bin/sh
# Go-free regeneration cycle of the whole NEX toolchain.
#
# Given one working nexvm executable and the compiler bytecode core.json,
# every part is rebuilt by the others and must reproduce itself:
#
#   nexvm + core.json  --stage 0 (runs nexc0)-->  nexc        (seed compiler)
#   nexc               --compiles-------------->  nexvm'      (the VM)
#   nexvm' + core.json --self-build------------>  core.json'  (NEX compiler)
#   nexvm' + core.json --stage 0--------------->  nexc'
#   nexc'              --compiles-------------->  nexvm''
#
# Success: core.json' = core.json, nexc' = nexc, nexvm'' = nexvm'.
# No Go, C toolchain, assembler or linker runs. The first nexvm may come
# from bootstrap.sh (which uses the hosted VM once) or from an earlier cycle.
#
# Usage: sh bootstrap/cycle.sh <macos|linux> <nexvm> <work-dir>
# NEX_EXEC  prefix to run ARM64 binaries (e.g. qemu-aarch64)
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TARGET=${1:?target: macos or linux}
SEED=$(CDPATH= cd -- "$(dirname -- "${2:?path to a nexvm executable}")" && pwd)/$(basename -- "$2")
OUT=${3:?work directory}
RUN=${NEX_EXEC:-}
CORE="$ROOT/cmd/nex/core.json"
mkdir -p "$OUT"
cd "$OUT"
rm -f nexc-a nexc-c nexvm-b nexvm-d core-b.json

stage0() { # $1 = nexvm, $2 = output name
  { echo nexc0; echo "$TARGET"; echo "$2"; echo "$ROOT/bootstrap/main.nex"; } > nexc0.args
  $RUN "$1" run "$CORE" "$ROOT/bootstrap/stage0.nex"
  chmod +x "$2"
}

stage0 "$SEED" nexc-a
$RUN ./nexc-a "$TARGET" nexvm-b "$ROOT/bootstrap/vm/main.nex"
$RUN ./nexvm-b self-build "$CORE" "$ROOT/core/main.nex" core-b.json
stage0 ./nexvm-b nexc-c
$RUN ./nexc-c "$TARGET" nexvm-d "$ROOT/bootstrap/vm/main.nex"

if command -v shasum >/dev/null 2>&1; then SUM="shasum -a 256"; else SUM=sha256sum; fi
$SUM nexc-a nexc-c nexvm-b nexvm-d core-b.json "$CORE"
cmp core-b.json "$CORE"
cmp nexc-a nexc-c
cmp nexvm-b nexvm-d
echo "PASS Go-free cycle ($TARGET): compiler, VM and compiler bytecode regenerate themselves"
