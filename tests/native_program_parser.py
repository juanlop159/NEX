"""Program-level grammar and exact input bounds, checked on native targets."""
import pathlib, shutil, subprocess, tempfile
from native_bootstrap import BIN,ROOT,MAC
from native_parser import literal,oracle

CASES=[
 ("fn main(){return i64(42);}",oracle("i64(42)"),9),
 ("fn main():i64{let x=i64(19);let y=i64(23);return x+y;}",oracle("i64(19)")+b"\x03\x00"+oracle("i64(23)")+b"\x03\x01"+b"\x02\x00\x02\x01\x04",27),
 ("fn main(){let a=i64(7);a=a*i64(6);return a;}",oracle("i64(7)")+b"\x03\x00\x02\x00"+oracle("i64(6)")+b"\x06\x03\x00\x02\x00",27),
 ("fn main(){let a=a;return a;}",b"",-2),
 ("fn main(){return x;}",b"",-2),
 ("fn main(){let a=i64(1);let a=i64(2);return a;}",b"",-2),
 ("fn main(){let a=i64(1);return a;} extra",b"",-2),
 ("fn main():bool{return i64(1);}",b"",-2),
 ("fn main(x){return i64(1);}",b"",-2),
 ("fn main(){x=i64(1);return x;}",b"",-2),
 ("fn main(){return i64(1)}",b"",-2),
]
DRIVER=r'''
use "native_parser.nex";
fn verify(src:string,n:i64,want:string,status:i64):i64 {
 let b=byte_buffer(i64(len(src)));let i=i64(0);
 while i<i64(len(src)) {b[i]=i64(src[i]);i=i+i64(1);}
 return check(b,n,want,status);
}
fn check(b:bytes,n:i64,want:string,status:i64):i64 {
 let out=byte_buffer(i64(256));let got=native_parse_unit(b,n,out);
 if got!=status {return i64(1);}
 if got>=i64(0) {
  if got!=i64(len(want)) {return i64(2);}
  let i=i64(0);while i<got {if out[i]!=i64(want[i]) {return i64(3);}i=i+i64(1);}
 }
 return i64(0);
}
'''
def run():
    cases=[(src,len(src.encode()),want,len(want) if status>=0 else status) for src,want,status in CASES]
    cases.extend([("i64(42)INVALID",7,oracle("i64(42)"),9),("i64(42)",8,b"",-2),
                  ("i64(42)",-1,b"",-2),('i64("42")',7,b"",-1)])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_lexer.nex","native_parser.nex"):shutil.copy(ROOT/"core"/f,d)
        for start in range(0,len(cases),5):
            batch=cases[start:start+5];lines=[DRIVER]
            for j,(src,n,want,status) in enumerate(batch):
                lines.append(f'fn case_{j}(){{return verify({literal(src.encode())},i64({n}),{literal(want)},i64({status}));}}')
            lines.append("fn main(){")
            for j in range(len(batch)):lines.append(f'if case_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            (d/"native-input.nex").write_text("\n".join(lines))
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe=d/("native-macos" if MAC else "native-linux");exe.chmod(0o755)
            if MAC:subprocess.run(["codesign","--verify","--strict",exe],check=True)
            r=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d)
            assert r.returncode==0,(r.returncode,cases)
            exe.unlink()
    print(f"PASS {len(cases)} native program grammar and exact length cases")

if __name__=="__main__":run()
