"""Standalone structured control flow: native compiler emits, kernel loads, program runs."""
import pathlib, shutil, subprocess, tempfile
from native_bootstrap import BIN,ROOT,MAC

# Expected results independent of either compiler. Keep fixtures within the
# documented 316-byte instruction budget (the CLI rejects larger programs).
CASES=[
 ("fn main(){let x=i64(0);if i64(2)<i64(3){x=i64(42);}return x;}",42),
 ("fn main(){let x=i64(42);if i64(3)<i64(2){x=i64(0);}return x;}",42),
 ("fn main(){let x=i64(0);if i64(3)==i64(2){x=i64(1);}else{x=i64(42);}return x;}",42),
 ("fn main(){let x=i64(0);if i64(-3)<i64(-2){x=i64(42);}else{x=i64(1);}return x;}",42),
 ("fn main(){let n=i64(3);while n>i64(0){n=n-i64(1);}return n+i64(42);}",42),
 ("fn main(){let n=i64(42);while n<i64(0){n=n+i64(1);}return n;}",42),
]
for op,a,b,yes in [("==",5,5,True),("!=",5,5,False),("<",5,5,False),("<=",5,5,True),(">",5,5,False),(">=",5,5,True)]:
    CASES.append((f"fn main(){{let x=i64(0);if i64({a}){op}i64({b}){{x=i64(1);}}return x;}}",int(yes)))
BAD=[
 "fn main(){if i64(0)==i64(1){let a=i64(7);}return a;}",
 "fn main(){let n=i64(0);while n<i64(1){let z=i64(2);}return n;}",
 "fn main(){if i64(1){ }return i64(0);}",
 "fn main(){else {}return i64(0);}",
 "fn main(){if i64(1)==i64(1){return i64(2);}return i64(0);}",
 "fn main(){if i64(1)==i64(1){",
]
def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        shutil.copytree(ROOT/"core",d/"core")
        (d/"native-input.nex").write_text((ROOT/"examples/native_expr_cli.nex").read_text().replace("../core/","core/"))
        subprocess.run([BIN,"run",ROOT/"core/native_linux.nex"],cwd=d,check=True)
        compiler=(d/"native-linux").rename(d/"compiler");compiler.chmod(0o755)
        if not MAC:
            for src,want in CASES:
                r=subprocess.run(["qemu-aarch64",compiler],input=src.encode(),capture_output=True,timeout=10)
                assert r.returncode==0 and r.stdout.startswith(b"\x7fELF"),(src,r)
                p=d/"program";p.write_bytes(r.stdout);p.chmod(0o755)
                assert subprocess.run(["qemu-aarch64",p],timeout=10).returncode==want,src
            for src in BAD:
                r=subprocess.run(["qemu-aarch64",compiler],input=src.encode(),capture_output=True,timeout=10)
                assert r.returncode==2 and r.stdout==b"",src
    print(f"PASS {len(CASES)} structured control-flow executions and {len(BAD)} rejections" if not MAC else "PASS structured compiler Linux cross-build")

if __name__=="__main__":run()
