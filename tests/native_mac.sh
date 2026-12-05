#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
[ "$(uname -s):$(uname -m)" = Darwin:arm64 ] || { echo 'Requires macOS arm64'; exit 1; }
BIN="$ROOT/bin/nex-darwin-arm64"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT HUP INT TERM
cd "$TMP"
# The NEX backend writes the ARM64 object directly. The platform linker only
# links that object against the standard macOS process-entry ABI.
check() {
  printf '%s\n' "$1" > native-input.nex
  "$BIN" run "$ROOT/core/native.nex"
  xcrun clang -arch arm64 native.o -o native
  status=0; ./native || status=$?
  [ "$status" -eq "$2" ] || { echo "expected exit $2, got $status" >&2; exit 1; }
}
check 'fn main() {let a=i64("9007199254740993");let b=i64("9007199254740990");return (a-b)*i64(14);}' 42
check 'fn main() {let a=i64(2);let b=i64(3);a=a+b;return a*i64(2);}' 10
check 'fn main() {return -i64(1);}' 255
check 'fn main() {return i64("-9223372036854775808")-i64("-9223372036854775808");}' 0
# Overflow must trap, not silently return a truncated result.
for src in 'fn main() {return i64("9223372036854775807")+i64(1);}' 'fn main() {return i64("9223372036854775807")*i64(2);}' 'fn main() {return -i64("-9223372036854775808");}'; do
  printf '%s\n' "$src" > native-input.nex
  "$BIN" run "$ROOT/core/native.nex"
  xcrun clang -arch arm64 native.o -o native
  status=0; ./native || status=$?
  [ "$status" -gt 128 ] || { echo "expected trap, got $status" >&2; exit 1; }
done
printf '%s\n' 'fn main() {return 1;}' > native-input.nex
if "$BIN" run "$ROOT/core/native.nex"; then echo 'accepted untyped return' >&2; exit 1; fi
echo 'PASS native ARM64 hardware smoke tests'
