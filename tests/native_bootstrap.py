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


def rejected():
    yield 'fn f(x:string){return i64(len(x));} fn main(){return f(i64(0));}', 'f argument 1: expected string'
    yield 'fn main(){return "x";}', 'type mismatch'
    yield 'fn f():list{return list();} fn main(){return i64(0);}', 'cannot escape'
    yield 'fn f(a:string){a[i64(0)]=i64(1);return i64(0);} fn main(){return f("x");}', 'type mismatch'
    yield 'fn f(x:unknown){return x;} fn main(){return i64(0);}', 'unknown native ABI type'
    yield 'fn f():bool{} fn main(){return i64(0);}', 'missing native return'
    yield 'fn main():bool{return 1;}', 'entry requires'
    yield 'fn f(a:list){return i64(0);} fn main(){let a=list();push(a,a);return f(a);}', 'type mismatch'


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
