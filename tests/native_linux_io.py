"""Linux-only I/O ABI and actual source -> file -> execution without a host VM."""
import pathlib
import shutil
import signal
import subprocess
import tempfile
from native_bootstrap import BIN, ROOT, MAC
from native_expr_elf import oracle

def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        shutil.copytree(ROOT/"core",d/"core")
        (d/"examples").mkdir()
        src=d/"native-input.nex"
        # Relative import resolution from the actual input path.
        src.write_text((ROOT/"examples/native_expr_cli.nex").read_text().replace('../core/','core/'))
        def build():
            subprocess.run([BIN,"run",ROOT/"core/native_linux.nex"],cwd=d,check=True)
            p=d/"native-linux";p.chmod(0o755);return p
        # Both host platforms must compile the Linux-only driver and reject
        # the same source when targeting a dual image or Mach-O object.
        for backend in ("native_image.nex","native.nex"):
            result=subprocess.run([BIN,"run",ROOT/"core"/backend],cwd=d,capture_output=True,text=True)
            assert result.returncode!=0 and "Linux-only image target" in result.stderr,result.stderr
        compiler=build().rename(d/"nex-expr-linux")
        assert not (d/"native-macos").exists()
        if not MAC:
            for expr,want in [("i64(42)",42),("(i64(19)+i64(23))*i64(2)",84),
                              ('i64("-9223372036854775808")%i64("-1")',0),
                              ("i64(42)"+" "*249,42),
                              ("fn main(){let x=i64(19);let y=i64(23);return x+y;}",42),
                              ("fn main():i64{let n=i64(7);n=n*i64(6);return n;}",42)]:
                assert len(expr.encode())<=256
                # Independent reference from the existing compiler.
                src.write_text(expr if expr.startswith("fn ") else "fn main(){return "+expr+";}")
                p=build();expected=p.read_bytes()
                assert expected==oracle(expected[188:])
                result=subprocess.run(["qemu-aarch64",compiler],input=expr.encode(),capture_output=True,timeout=10)
                assert result.returncode==0 and result.stdout==expected and not result.stderr,(expr,result)
                # Only the standalone compiler produced this file.
                output=d/"compiled";output.write_bytes(result.stdout);output.chmod(0o755)
                assert subprocess.run(["qemu-aarch64",output],timeout=10).returncode==want
            for raw,status in [(b"",2),(b"i64(1)+",2),(b"i64(42)"+b" "*250,1),
                               (b'i64("9223372036854775808")',2),
                               (b"fn main(){let a=a;return a;}",2),
                               (b"fn main(){return x;}",2),
                               (b"fn main(){let a=i64(1);let a=i64(2);return a;}",2),
                               (b"fn main(){return i64(1);} fn f(){return i64(0);}",2)]:
                r=subprocess.run(["qemu-aarch64",compiler],input=raw,capture_output=True,timeout=10)
                assert r.returncode==status and r.stdout==b"",r
        # Every platform validates types, target separation and arity.
        for raw in [
            'fn main(){let b=byte_buffer(i64(8));return linux_read(i64(0),b,i64(0));}',
            'fn main(){return linux_write(i64(1),"x",i64(0),i64(1));}',
        ]:
            src.write_text(raw)
            r=subprocess.run([BIN,"run",ROOT/"core/native_linux.nex"],cwd=d,capture_output=True)
            assert r.returncode!=0
        if not MAC:
            for offset,count in [(-1,1),(9,0),(8,1),(0,-1),(7,2)]:
                src.write_text(f'fn main(){{let b=byte_buffer(i64(8));return linux_read(i64(0),b,i64({offset}),i64({count}));}}')
                p=build()
                r=subprocess.run(["qemu-aarch64",p],input=b"x",capture_output=True,timeout=10)
                assert r.returncode in (-signal.SIGTRAP,128+signal.SIGTRAP),(offset,count,r)
            src.write_text('fn main(){let b=byte_buffer(i64(8));return linux_write(i64(-1),b,i64(8),i64(0));}')
            p=build()
            # EBADF from the kernel, not a bounds trap.
            assert subprocess.run(["qemu-aarch64",p],capture_output=True,timeout=10).returncode==247
    print("PASS Linux target separation and I/O typing"+("; standalone compiler, exact ELF output, execution and bounds" if not MAC else " (cross-compile only)"))

if __name__=="__main__":run()
