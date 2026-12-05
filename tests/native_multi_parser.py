"""Second-pass resolution tests with independently constructed IR."""
import pathlib, shutil, struct, subprocess, tempfile
from native_bootstrap import BIN,ROOT,MAC
from native_parser import literal,oracle

def get(slot):return bytes([2,slot])
def call(slot,arity):return bytes([48,slot,0,0,0,arity])
def fixture(src,parts):
    index=b"";ir=b""
    for p in parts:
        index+=struct.pack("<HH",len(ir),len(ir)+len(p))
        ir+=p
    return src,ir,index,len(parts)

VALID=[
 fixture("fn main(){return twice(i64(21));} fn twice(x:i64){return x+x;}",
         [oracle("i64(21)")+call(1,1),get(0)+get(0)+bytes([4])]),
 fixture("fn f(x:i64){return g(x);} fn g(y:i64){return f(y);} fn main(){return f(i64(1));}",
         [get(0)+call(1,1),get(0)+call(0,1),oracle("i64(1)")+call(0,1)]),
 fixture("fn main(){return add(id(i64(19)),id(i64(23)));} fn id(x:i64){return x;} fn add(a:i64,b:i64){return a+b;}",
         [oracle("i64(19)")+call(1,1)+oracle("i64(23)")+call(1,1)+call(2,2),get(0),get(0)+get(1)+bytes([4])]),
 fixture("fn zero(){return i64(42);} fn main(){return zero();}",[oracle("i64(42)"),call(0,0)]),
 fixture("fn f(x:i64){if x==i64(0){return i64(42);}return x;} fn main(){return f(i64(0));}",
         [get(0)+oracle("i64(0)")+bytes([30])+oracle("i64(42)")+bytes([49,37])+get(0),oracle("i64(0)")+call(0,1)]),
]
VALID.append(fixture("fn main(){return f14();} "+" ".join(f"fn f{i}(){{return i64({i});}}" for i in range(15)),[call(15,0)]+[oracle(f"i64({i})") for i in range(15)]))
VALID.append(fixture("fn main(){return f30();} "+" ".join(f"fn f{i}(){{return i64({i});}}" for i in range(31)),[call(31,0)]+[oracle(f"i64({i})") for i in range(31)]))
VALID.append(fixture("fn main(){let x=i64(0);if x==i64(0){let a=i64(42);x=a;}else{let a=i64(1);x=a;}let b=x;return b;}",
 [oracle("i64(0)")+bytes([3,0])+get(0)+oracle("i64(0)")+bytes([30])+oracle("i64(42)")+bytes([3,1])+get(1)+bytes([3,0,36])+oracle("i64(1)")+bytes([3,1])+get(1)+bytes([3,0,37])+get(0)+bytes([3,1])+get(1)]))
VALID.append(fixture("fn main(){f();return i64(42);} fn f(){return i64(0);}",[call(1,0)+bytes([50])+oracle("i64(42)"),oracle("i64(0)")]))
VALID.append(fixture("fn main(){if i64(1)==i64(1)||i64(2)==i64(3)&&i64(4)==i64(5){return i64(42);}return i64(0);}",
 [oracle("i64(1)")+oracle("i64(1)")+bytes([51,58])+oracle("i64(2)")+oracle("i64(3)")+bytes([51,57])+oracle("i64(4)")+oracle("i64(5)")+bytes([51,59,59])+oracle("i64(0)")+bytes([31])+oracle("i64(42)")+bytes([49,37])+oracle("i64(0)")]))
BAD=[
 "fn main(){if i64(1)==i64(1)&&{return i64(42);}return i64(0);}",
 "fn main(){if i64(1)==i64(1){let x=i64(42);}return x;}",
 "fn main(){if i64(1)==i64(1){let x=i64(42);}else{return x;}return i64(0);}",
 "fn main(){let x=i64(0);if x==i64(0){let x=i64(1);}return x;}",
 "fn main(){let x=i64(0);x();return x;}",
 "fn main(){return missing();}",
 "fn main(){return f();} fn f(x:i64){return x;}",
 "fn main(){return f(i64(1),);} fn f(x:i64){return x;}",
 "fn main(){return f(i64(1),i64(2));} fn f(x:i64){return x;}",
 "fn main(){return main();}",
 "fn main(){let f=i64(1);return f();} fn f(){return i64(0);}",
 "fn main(){return i64(0);} fn f(){return unknown;}",
 "fn main(){return i64(0);} fn f(){return i64(1)}",
 "fn main(){if i64(1)==i64(1){return i64(42);}}",
 "fn main(){if i64(1)==i64(1){return;}return i64(0);}",
]
DRIVER=r'''
use "native_multi_parser.nex";
fn verify_buffers(src:bytes,table:bytes,ir:bytes,index:bytes,want:string,wi:string,status:i64):i64 {
 let count=native_parse_functions(src,i64(len(src)),table,ir,index);
 if count!=status {return i64(1);}
 if count>=i64(0) {
  if i64(len(wi))!=count*i64(4) {return i64(2);}
  let i=i64(0);while i<i64(len(wi)) {if index[i]!=i64(wi[i]) {return i64(3);}i=i+i64(1);}
  i=i64(0);while i<i64(len(want)) {if ir[i]!=i64(want[i]) {return i64(4);}i=i+i64(1);}
 }
 return i64(0);
}
fn verify(src:bytes,want:string,wi:string,status:i64,cap:i64):i64 {
 let table=byte_buffer(i64(384));let ir=byte_buffer_large(i64(512));let index=byte_buffer(cap);
 return verify_buffers(src,table,ir,index,want,wi,status);
}
fn check(raw:string,want:string,wi:string,status:i64,cap:i64):i64 {
 let src=byte_buffer_large(i64(len(raw)));let i=i64(0);
 while i<i64(len(raw)) {src[i]=i64(raw[i]);i=i+i64(1);}
 return verify(src,want,wi,status,cap);
}
'''
def run():
    cases=[(*x,128) for x in VALID]+[(s,b"",b"",-2,128) for s in BAD]
    cases.append(("fn main(){return i64(1);}",b"",b"",-4,3))
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_multi_parser.nex","native_function_directory.nex","native_parser.nex","native_lexer.nex"):
            shutil.copy(ROOT/"core"/f,d)
        for start in range(0,len(cases),4):
            batch=cases[start:start+4];lines=[DRIVER]
            for j,(src,want,wi,status,cap) in enumerate(batch):
                lines.append(f'fn case_{j}(){{return check({literal(src.encode())},{literal(want)},{literal(wi)},i64({status}),i64({cap}));}}')
            lines.append("fn main(){")
            for j in range(len(batch)):
                lines.append(f'if case_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            (d/"native-input.nex").write_text("\n".join(lines))
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe=d/("native-macos" if MAC else "native-linux");exe.chmod(0o755)
            if MAC:subprocess.run(["codesign","--verify","--strict",exe],check=True)
            r=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d,timeout=20)
            assert r.returncode==0,(r.returncode,cases)
            exe.unlink()
    print(f"PASS {len(VALID)} exact multi-function IR cases and {len(cases)-len(VALID)} negative cases")

if __name__=="__main__":run()
