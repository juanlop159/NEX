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
check 'fn main() {let i=i64(0);let s=i64(0);while i<i64(10) {if i%i64(2)==i64(0) {s=s+i;}i=i+i64(1);}return s;}' 20
check 'fn main() {let a=i64("-19");return -(a/i64(4));}' 4
check 'fn main() {return i64("-9223372036854775808")%i64("-1");}' 0
check 'fn main() {if i64(1)==i64(1) || i64(1)/i64(0)==i64(1) {return i64(42);}return i64(0);}' 42
check 'fn main() {if i64(1)==i64(2) && i64(1)/i64(0)==i64(1) {return i64(0);}return i64(42);}' 42
for src in 'fn main() {return i64(1)/i64(0);}' 'fn main() {return i64("-9223372036854775808")/i64("-1");}' 'fn main() {return i64(1)%i64(0);}'; do
  printf '%s\n' "$src" > native-input.nex
  "$BIN" run "$ROOT/core/native.nex"
  xcrun clang -arch arm64 native.o -o native
  status=0; ./native || status=$?
  [ "$status" -gt 128 ] || { echo "expected division trap, got $status" >&2; exit 1; }
done
echo 'PASS native control flow and division smoke tests'
# Native calls and recursive ABI frames, including eight argument registers.
check 'fn add(a,b){return a+b;} fn main(){return add(i64(19),i64(23));}' 42
check 'fn main(){return f(i64(21))+f(i64(7));} fn f(x){return x*i64(2);}' 56
check 'fn f(a,b,c,d,e,f,g,h){return a+b+c+d+e+f+g+h;} fn main(){return f(i64(1),i64(2),i64(3),i64(4),i64(5),i64(6),i64(7),i64(8));}' 36
check 'fn fact(n){if n<=i64(1){return i64(1);}return n*fact(n-i64(1));} fn main(){return fact(i64(5));}' 120
check 'fn fib(n){if n<=i64(1){return n;}return fib(n-i64(1))+fib(n-i64(2));} fn main(){return fib(i64(12));}' 144
check 'fn even(n){if n==i64(0){return i64(1);}return odd(n-i64(1));} fn odd(n){if n==i64(0){return i64(0);}return even(n-i64(1));} fn main(){return even(i64(99));}' 0
echo 'PASS native function calls and recursion'

# Tail recursion must handle depths far exceeding normal recursive stack use.
check 'fn sum(n,a){if n==i64(0){return a;}return sum(n-i64(1),a+n);} fn main(){return sum(i64(1000000),i64(0))%i64(251);}' 136
check 'fn swap(n,a,b){if n==i64(0){return a;}return swap(n-i64(1),b,a);} fn main(){return swap(i64(1000001),i64(17),i64(42));}' 42
check 'fn main(){return -i64(-42);}' 42
echo 'PASS constant encoding and bounded self-tail recursion on ARM64'

check 'fn main(){let a=list();let b=a;push(b,i64(7));a[i64(0)]=i64(42);return pop(b);}' 42
check 'fn main(){let a=list();let i=i64(0);while i<i64(32){push(a,i);i=i+i64(1);}let s=i64(0);while i64(len(a))>i64(0){s=s+pop(a);}return s%i64(251);}' 245
check 'fn f(n){let a=list();push(a,n);if n==i64(0){return pop(a);}return f(n-i64(1))+pop(a);} fn main(){return f(i64(6));}' 21
for src in 'fn main(){let a=list();return pop(a);}' 'fn main(){let a=list();push(a,i64(1));return a[i64(-1)];}' 'fn main(){let a=list();let i=i64(0);while i<i64(33){push(a,i);i=i+i64(1);}return i64(0);}'; do
  printf '%s\n' "$src" > native-input.nex
  "$BIN" run "$ROOT/core/native.nex"
  xcrun clang -arch arm64 native.o -o native
  status=0; ./native || status=$?
  [ "$status" -gt 128 ] || { echo "expected list trap, got $status" >&2; exit 1; }
done
echo 'PASS bounded local list hardware tests'

check 'fn main(){let s="NEX";return i64(s[i64(1)]);}' 69
check 'fn main(){let s="mañana";return i64(len(s));}' 7
check 'fn main(){let i=i64(0);let n=i64(0);while i<i64(3){let a="NEX";n=n+i64(a[i]);i=i+i64(1);}return n;}' 235
for src in 'fn main(){let s="";return i64(s[i64(0)]);}' 'fn main(){let s="NEX";return i64(s[i64(-1)]);}' 'fn main(){let s="NEX";return i64(s[i64(3)]);}'; do
  printf '%s\n' "$src" > native-input.nex
  "$BIN" run "$ROOT/core/native.nex"
  xcrun clang -arch arm64 native.o -o native
  status=0; ./native || status=$?
  [ "$status" -gt 128 ] || { echo "expected string trap, got $status" >&2; exit 1; }
done
echo 'PASS native immutable byte strings'
