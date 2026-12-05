"""Conformance for the native ABI on the same direct-image path as users."""
import pathlib
import platform
import signal
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAC = platform.system() == "Darwin"
BIN = ROOT / "bin" / ("nex-darwin-arm64" if MAC else "nex-linux-amd64")


def cases():
    yield 'fn ok(x:i64):bool{return x<i64(2);} fn main(){if ok(i64(1)){return i64(42);}return i64(0);}', 42
    yield 'fn f(a:string,b:list){push(b,i64(a[i64(1)]));return i64(len(b));} fn main(){let l=list();return f("λ",l)+pop(l);}', "λ".encode()[1]+1
    # Each recursive call borrows a different frame. Reusing the outgoing
    # frame would overwrite the list before its element is read.
    yield '''fn f(prev:list,n:i64){let l=list();push(l,n);if n==i64(0){return pop(prev);}
      return f(l,n-i64(1));} fn main(){let l=list();return f(l,i64(5));}''', 1
    yield 'fn read1(s:string){return i64(s[i64(-1)]);} fn main(){return read1("x");}', "trap"
    yield 'fn plus(a:list){return a[i64(0)]+i64(1);} fn main(){let l=list();push(l,i64("9223372036854775807"));return plus(l);}', "trap"

    yield 'fn fill(b:bytes,n:i64){b[n]=i64(255);return b[n];} fn main(){let b=byte_buffer(i64(504));return fill(b,i64(503))-b[i64(0)];}', 255
    yield 'fn main(){let b=byte_buffer(i64(0));return i64(len(b));}', 0
    yield 'fn main(){let b=byte_buffer(i64(504));let c=byte_buffer(i64(0));return i64(0);}', "trap"
    yield 'fn main(){let b=byte_buffer(i64(0));return b[i64(0)];}', "trap"
    for size in [-1, 505, 2**63-1]:
        yield f'fn main(){{let b=byte_buffer(i64("{size}"));return i64(len(b));}}', "trap"
    for index, value in [(-1, 0), (8, 0), (0, -1), (7, 256), (0, 2**63-1)]:
        yield f'fn main(){{let b=byte_buffer(i64(8));b[i64({index})]=i64("{value}");return i64(0);}}', "trap"
    yield """fn main(){let a=byte_buffer(i64(2));a[i64(0)]=i64(47);let i=i64(0);
        while i<i64(16){let b=byte_buffer(i64(1));b[i64(0)]=i;i=i+i64(1);}
        return a[i64(0)];}""", 47
    yield """fn recur(n:i64){let b=byte_buffer(i64(504));if n==i64(0){return b[i64(0)];}
        b[i64(0)]=i64(42);return recur(n-i64(1));}fn main(){return recur(i64(10000));}""", 0
    yield """fn mutate(b:bytes,a:bytes){a[i64(1)]=i64(241);return b[i64(1)];}
        fn main(){let a=byte_buffer(i64(2));return mutate(a,a);}""", 241
    # Large regions are opt-in; the small allocator retains its individual cap.
    yield 'fn main(){let b=byte_buffer_large(i64(2040));b[i64(2039)]=i64(42);return b[i64(2039)]+b[i64(0)];}',42
    yield 'fn main(){let a=byte_buffer(i64(504));let b=byte_buffer_large(i64(1528));b[i64(1527)]=i64(42);return b[i64(1527)]+a[i64(503)];}',42
    yield 'fn main(){let a=byte_buffer(i64(505));let b=byte_buffer_large(i64(0));return i64(len(a));}',"trap"
    yield 'fn main(){let a=byte_buffer_large(i64(2040));let b=byte_buffer(i64(0));return i64(0);}',"trap"
    yield 'fn main(){let a=byte_buffer_large(i64(2041));return i64(len(a));}',"trap"
    yield 'fn main(){let a=byte_buffer_large(i64(-1));return i64(len(a));}',"trap"
    yield 'fn main(){let a=byte_buffer_large(i64("9223372036854775807"));return i64(len(a));}',"trap"
    yield 'fn main(){let a=byte_buffer_large(i64(2040));return a[i64(2040)];}',"trap"
    yield 'fn f(n:i64){let a=byte_buffer_large(i64(2040));if n==i64(0){return a[i64(2039)];}a[i64(2039)]=i64(42);return f(n-i64(1));}fn main(){return f(i64(1000));}',0
    yield 'fn f(a:bytes){a[i64(1023)]=i64(42);return a[i64(1023)];}fn main(){let a=byte_buffer_large(i64(1024));return f(a);}',42
    # A loop in the gap between allocation sites does not reallocate either list.
    yield 'fn main(){let a=list();push(a,i64(19));let n=i64(0);while n<i64(5){n=n+i64(1);}let b=list();push(b,i64(23));return a[i64(0)]+b[i64(0)];}',42
    # Historical programs may declare a function named byte_buffer.
    yield 'fn byte_buffer(x){return x;} fn main(){return byte_buffer(i64(37));}', 37


def rejected():
    yield 'fn f(x:string){return i64(len(x));} fn main(){return f(i64(0));}', 'f argument 1: expected string'
    yield 'fn main(){return "x";}', 'type mismatch'
    yield 'fn f():list{return list();} fn main(){return i64(0);}', 'cannot escape'
    yield 'fn f(a:string){a[i64(0)]=i64(1);return i64(0);} fn main(){return f("x");}', 'type mismatch'
    yield 'fn f(x:unknown){return x;} fn main(){return i64(0);}', 'unknown native ABI type'
    yield 'fn f():bool{} fn main(){return i64(0);}', 'missing native return'
    yield 'fn main():bool{return 1;}', 'entry requires'
    yield 'fn f(a:list){return i64(0);} fn main(){let a=list();push(a,a);return f(a);}', 'type mismatch'

    yield 'fn f(b:bytes){return i64(len(b));}fn main(){return f("x");}', 'expected bytes'
    yield 'fn main(){return byte_buffer(i64(8));}', 'type mismatch'
    yield 'fn main(){return byte_buffer(1);}', 'type mismatch'
    yield 'fn main(){return byte_buffer();}', 'wrong arity'
    yield 'fn main(){return byte_buffer_large();}', 'wrong arity'
    yield 'fn main(){return byte_buffer_large(i64(8));}', 'type mismatch'


def run():
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        source = folder / "native-input.nex"
        for program, expected in cases():
            source.write_text(program)
            subprocess.run([BIN, "run", ROOT / "core/native_image.nex"], cwd=folder, check=True, stdout=subprocess.DEVNULL)
            exe = folder / ("native-macos" if MAC else "native-linux")
            exe.chmod(0o755)
            if MAC:
                subprocess.run(["codesign", "--verify", "--strict", exe], check=True)
            command = [exe] if MAC else ["qemu-aarch64", exe]
            result = subprocess.run(command, cwd=folder).returncode
            if expected == "trap":
                assert result in (-signal.SIGTRAP, 128 + signal.SIGTRAP), (result, program)
            else:
                assert result == expected, (result, expected, program)
            # Each execution uses a fresh inode for macOS code signing.
            exe.unlink()
        for program, message in rejected():
            source.write_text(program)
            result = subprocess.run([BIN, "run", ROOT / "core/native.nex"], cwd=folder, capture_output=True, text=True)
            assert result.returncode and message in result.stderr, (program, result.stderr)
    print("PASS native bootstrap ABI", len(list(cases())), "executions and", len(list(rejected())), "diagnostics")


if __name__ == "__main__":
    run()
