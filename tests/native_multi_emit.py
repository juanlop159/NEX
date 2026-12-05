"""Native compiler emits multi-function ELF, then executes it independently."""
import pathlib, shutil, struct, subprocess, tempfile
from native_bootstrap import BIN,ROOT,MAC
CASES=[
 ("fn main(){return twice(i64(21));} fn twice(x:i64){return x+x;}",42),
 ("fn mul(a:i64,b:i64):i64{return a*b;} fn main(){return mul(i64(6),i64(7));}",42),
 ("fn main(){return i64(10)+add(id(i64(19)),id(i64(13)));} fn id(x:i64){return x;} fn add(a:i64,b:i64){return a+b;}",42),
 ("fn f(n:i64){let r=i64(1);if n>i64(1){r=n*f(n-i64(1));}return r;} fn main(){return f(i64(5));}",120),
 ("fn f(n:i64){let r=i64(42);if n>i64(0){r=g(n-i64(1));}return r;} fn g(n:i64){let r=i64(41);if n>i64(0){r=f(n-i64(1));}return r;} fn main(){return f(i64(4));}",42),
 ("fn main(){return sum(i64(1),i64(2),i64(3),i64(4),i64(5),i64(6),i64(7),i64(14));} fn sum(a:i64,b:i64,c:i64,d:i64,e:i64,f:i64,g:i64,h:i64){return a+b+c+d+e+f+g+h;}",42),
 ("fn main(){return zero();} fn zero(){return i64(42);}",42),
 ("fn fact(n:i64){if n<=i64(1){return i64(1);}return n*fact(n-i64(1));} fn main(){return fact(i64(5));}",120),
 ("fn main(){return f(i64(0))+f(i64(1));} fn f(n:i64){if n==i64(0){return i64(19);}else{return i64(23);}return i64(0);}",42),
 ("fn main(){return f(i64(1));} fn f(n:i64){while n>i64(0){return i64(42);}return i64(0);}",42),
 ("fn main(){return f(i64(1));} fn f(n:i64){if n>i64(0){return i64(42);}return i64(1)/i64(0);}",42),
 ("fn main(){return f(i64(0));} fn f(n:i64){if n>i64(0){return i64(1)/i64(0);}return i64(42);}",42),
 ("fn main(){let n=i64(0);while inc(n)<i64(42){n=inc(n);}return inc(n);} fn inc(n:i64){return n+i64(1);}",42),
]
CASES.append(("fn main(){return f14();} "+" ".join(f"fn f{i}(){{return f{i-1}();}}" if i else "fn f0(){return i64(42);}" for i in range(15)),42))
CASES.append(("fn main(){return f30();} "+" ".join(f"fn f{i}(){{return f{i-1}();}}" if i else "fn f0(){return i64(42);}" for i in range(31)),42))
CASES.extend([
 ("fn main(){return f(i64(1))+f(i64(0));} fn f(x:i64){let r=i64(0);if x==i64(1){let a=i64(19);r=a;}else{let a=i64(23);r=a;}return r;}",42),
 ("fn main(){return f();} fn f(){let x=i64(0);while x<i64(6){let y=i64(7);x=x+i64(1);}let y=i64(7);return x*y;}",42),
 ("fn main(){f(i64(2));return f(i64(6));} fn f(x:i64){if x>i64(0){let r=x*i64(7);return r;}return i64(0);}",42),
 ("fn main(){return f(i64(3));} fn f(n:i64){if n>i64(1){let r=f(n-i64(1));return n*r;}return i64(7);}",42),
])
CASES.extend([
 ("fn main(){return f(i64(0));} fn f(x:i64){if x!=i64(0)&&i64(10)/x>i64(0){return i64(1);}return i64(42);}",42),
 ("fn main(){return f(i64(0));} fn f(x:i64){if x==i64(0)||i64(1)/x>i64(0){return i64(42);}return i64(0);}",42),
 ("fn main(){return f();} fn f(){if i64(1)==i64(1)||i64(2)==i64(3)&&i64(1)/i64(0)>i64(0){return i64(42);}return i64(0);}",42),
 ("fn main(){return f();} fn f(){if i64(0)==i64(1)||i64(2)==i64(2)&&i64(3)==i64(3){return i64(42);}return i64(0);}",42),
 ("fn main(){return f();} fn f(){let x=i64(0);while x<i64(6)&&x<i64(8){x=x+i64(1);}return x*i64(7);}",42),
 ("fn main(){return f();} fn f(){if i64(-2)<i64(0)&&i64(2)>=i64(2)&&i64(2)<=i64(2)&&i64(4)>i64(3)&&i64(1)!=i64(0){return i64(42);}return i64(0);}",42),
])
BAD=[
 "fn main(){if i64(1)==i64(1)||{return i64(42);}return i64(0);}",
 "fn main(){if i64(1)==i64(1){let x=i64(1);}return x;}",
 "fn main(){while i64(0)==i64(1){let x=i64(1);}return x;}",
 "fn main(){let a=i64(0);if a==i64(0){let a=i64(42);}return a;}",
 "fn main(){return i64(0);}"+" ".join(f"fn f{i}(){{return i64(0);}}" for i in range(32)),
 "fn main(){return unknown();}",
 "fn main(){return f(i64(1));} fn f(){return i64(0);}",
 "fn main(){return main();}",
 "fn main(){return f();} fn f(){return x;}",
]
def verify_calls(raw):
    code=raw[188:]
    words=struct.unpack("<"+"I"*(len(code)//4),code)
    calls=0
    for i,w in enumerate(words):
        if w&0xfc000000==0x94000000:
            delta=w&0x3ffffff
            if delta&0x2000000:delta-=0x4000000
            target=i+delta
            assert 0<=target<len(words), (i,target)
            assert words[target]==2847898621, (i,target,hex(words[target]))
            calls+=1
    assert calls>0
def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        shutil.copytree(ROOT/"core",d/"core")
        (d/"native-input.nex").write_text((ROOT/"examples/native_multi_cli.nex").read_text().replace("../core/","core/"))
        subprocess.run([BIN,"run",ROOT/"core/native_linux.nex"],cwd=d,check=True)
        compiler=d/"native-linux";compiler.chmod(0o755)
        if not MAC:
            for src,want in CASES:
                def compile():
                    return subprocess.run(["qemu-aarch64",compiler],input=src.encode(),capture_output=True,timeout=15)
                r=compile()
                assert r.returncode==0 and r.stderr==b"" and r.stdout[:4]==b"\x7fELF",(src,r)
                assert len(r.stdout)<=1980 and len(r.stdout)%4==0
                verify_calls(r.stdout)
                assert compile().stdout==r.stdout
                p=d/"program";p.write_bytes(r.stdout);p.chmod(0o755)
                assert subprocess.run(["qemu-aarch64",p],timeout=10).returncode==want,src
            for src in BAD:
                r=subprocess.run(["qemu-aarch64",compiler],input=src.encode(),capture_output=True,timeout=15)
                assert r.returncode==2 and r.stdout==b"" and r.stderr.startswith(b"nex: "),src
            for src,needle,line in [
                ("fn main(){return f();}\nfn f(){return absent();}","absent",2),
                ("fn main(){return f();}\nfn f(){return i64(1) + ;}",";",2),
                ("fn main(){return f(i64(1));}\nfn f(){return i64(0);}","f(",1),
            ]:
                r=subprocess.run(["qemu-aarch64",compiler],input=src.encode(),capture_output=True,timeout=15)
                offset=src.rindex(needle) if needle!="f(" else src.index(needle)
                assert r.returncode==2 and r.stdout==b"", (src,r)
                assert f"near byte {offset} (line {line})".encode() in r.stderr,(src,r.stderr,offset)
            src=b"fn main(){return i64(42);}"
            exact=src+b" "*(2024-len(src))
            def compile_raw(raw):
                return subprocess.run(["qemu-aarch64",compiler],input=raw,capture_output=True,timeout=15)
            a,b=compile_raw(src),compile_raw(exact)
            assert a.returncode==b.returncode==0 and a.stdout==b.stdout and not b.stderr,(a,b)
            r=compile_raw(exact+b" ")
            assert r.returncode==1 and not r.stdout and r.stderr==b"nex: source exceeds 2024 bytes\n",r
            # 9n literal bytes plus n-1 ADDs. 205 terms exceed 2040 IR bytes;
            # 204 fit IR but exceed the deliberately unchanged code capacity.
            for n,needle in [(205,b"IR capacity exceeded"),(204,b"code or ELF capacity exceeded")]:
                raw=("fn main(){return "+"+".join(["i64(1)"]*n)+";}").encode()
                assert len(raw)<=2024
                r=compile_raw(raw)
                assert r.returncode==2 and not r.stdout and needle in r.stderr,(n,r)
    print(f"PASS {len(CASES)} standalone multi-function executions, deterministic BL targets and {len(BAD)} rejections" if not MAC else "PASS multi-function Linux compiler cross-build")
if __name__=="__main__":run()
