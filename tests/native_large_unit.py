"""Run the larger compiler and emitted program, checking capacity and determinism."""
import pathlib, shutil, subprocess, tempfile, struct
from native_bootstrap import BIN, ROOT, MAC

def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        shutil.copytree(ROOT/"core",d/"core")
        (d/"native-input.nex").write_text((ROOT/"examples/native_unit_cli.nex").read_text().replace("../core/","core/"))
        subprocess.run([BIN,"run",ROOT/"core/native_linux.nex"],cwd=d,check=True)
        compiler=d/"native-linux";compiler.chmod(0o755)
        if not MAC:
            def compile(src):
                return subprocess.run(["qemu-aarch64",compiler],input=src,capture_output=True,timeout=15)
            # 20 independently predicted increments exceed the old 316-byte code limit.
            src=("fn main(){let n=i64(2);"+"n=n+i64(2);"*20+"return n;}").encode()
            assert len(src)>0
            result=compile(src)
            assert result.returncode==0 and result.stdout[:4]==b"\x7fELF" and not result.stderr,result
            assert len(result.stdout)>504 and len(result.stdout)<=1980
            assert struct.unpack_from("<Q",result.stdout,96)[0]==len(result.stdout)
            assert compile(src).stdout==result.stdout
            program=d/"program";program.write_bytes(result.stdout);program.chmod(0o755)
            assert subprocess.run(["qemu-aarch64",program],timeout=10).returncode==42
            base=b"i64(42)"
            r=compile(base+b" "*(1024-len(base)));assert r.returncode==0 and not r.stderr
            for invalid,status in [(base+b" "*(1025-len(base)),1),(b"fn main(){let a=a;return a;}",2),
                                   (("fn main(){let n=i64(0);"+"n=n+i64(1);"*75+"return n;}").encode(),2)]:
                r=compile(invalid);assert r.returncode==status and not r.stdout and r.stderr.startswith(b"nex: "),(invalid,r)
            # Diagnostics must never contaminate the executable stream.
            missing=b"# first\nfn main(){\nreturn missing;\n}"
            for raw,want in [
                (b'i64("unterminated',b"lexical error near byte 4 (line 1)"),
                (b'i64("9223372036854775808")',b"integer literal out of range near byte 4 (line 1)"),
                (missing,b"invalid or unsupported syntax/IR near byte "+str(missing.index(b"missing")).encode()+b" (line 3)"),
                (base+b" "*(1025-len(base)),b"source exceeds 1024 bytes"),
            ]:
                r=compile(raw)
                assert r.returncode in (1,2) and not r.stdout and r.stderr==b"nex: "+want+b"\n",(raw,r)
            # Fits source and IR limits but exceeds the machine-code budget.
            raw=("fn main(){let n=i64(0);"+"n=n+i64(1);"*60+"return n;}").encode()
            assert len(raw)<=1024
            r=compile(raw)
            assert r.returncode==2 and not r.stdout and r.stderr==b"nex: code or ELF capacity exceeded\n",r
    print("PASS large-region standalone compiler: source and code capacity, repeatability, emitted program and limits" if not MAC else "PASS large-region compiler cross-build")

if __name__=="__main__":run()
