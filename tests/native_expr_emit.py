"""Compare a natively executing emitter with the existing hosted emitter.
The generated code is not executed from writable memory. An independently
linked/signed image carrying exactly the compared bytes is executed instead."""
import pathlib
import shutil
import struct
import subprocess
import tempfile
from native_bootstrap import BIN, ROOT, MAC
from native_parser import literal, oracle

CASES=[
 ('i64(42)',42),
 ('i64(1)+i64(2)*i64(3)',7),
 ('(i64(1)+i64(2))*i64(3)',9),
 ('i64(9)-i64(3)-i64(1)',5),
 ('i64(18)/i64(3)%i64(5)',1),
 ('-(-i64(5)+i64(2))',3),
 ('i64("9223372036854775807")%i64(251)',159),
 ('i64("-9223372036854775808")%i64("-1")',0),
 ('i64(-42)',214),
 ('i64("65536")+i64(1)',1),
 ('i64("9007199254740993")%i64(251)',None),
]
DRIVER=r'''
use "native_expr_emit.nex";
fn verify_lower(ir:bytes,n:i64,want:string,cap:i64,status:i64):i64 {
 let out=byte_buffer(cap);let got=native_lower_expr(ir,n,out);
 if got!=status {return i64(1);}
 if got>=i64(0) {
  if got!=i64(len(want)) {return i64(2);}
  let i=i64(0);while i<got {if out[i]!=i64(want[i]) {return i64(3);}i=i+i64(1);}
 }
 return i64(0);
}
fn verify_parse(src:bytes,want:string):i64 {
 let ir=byte_buffer(i64(256));let n=native_parse_expr(src,ir);
 if n<i64(0) {return i64(4);}
 return verify_lower(ir,n,want,i64(len(want)),i64(len(want)));
}
fn verify(src:string,want:string):i64 {
 let b=byte_buffer(i64(len(src)));let i=i64(0);
 while i<i64(len(src)) {b[i]=i64(src[i]);i=i+i64(1);}
 return verify_parse(b,want);
}
fn multi_verify(raw:string,want:i64,slots:i64):i64 {
 let b=byte_buffer(i64(len(raw)));let i=i64(0);
 while i<i64(len(raw)) {b[i]=i64(raw[i]);i=i+i64(1);}
 let table=byte_buffer(i64(12));let meta=list();push(meta,i64(0));
 let got=ng_peak_range(b,i64(0),i64(len(b)),meta,table,i64(0),i64(1));
 if got!=want {return i64(1);}
 if got>=i64(0) && meta[i64(0)]!=slots {return i64(2);}
 return i64(0);
}
fn invalid(raw:string,n:i64,cap:i64,status:i64):i64 {
 let b=byte_buffer(i64(len(raw)));let i=i64(0);
 while i<i64(len(raw)) {b[i]=i64(raw[i]);i=i+i64(1);}
 return verify_lower(b,n,"",cap,status);
}
'''
def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_lexer.nex","native_parser.nex","native_expr_emit.nex"):shutil.copy(ROOT/"core"/f,d)
        refs=[]
        exe=d/("native-macos" if MAC else "native-linux")
        def build(src):
            (d/"native-input.nex").write_text(src)
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe.chmod(0o755)
            if MAC:subprocess.run(["codesign","--verify","--strict",exe],check=True)
        def execute():
            code=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d).returncode
            exe.unlink()
            return code
        for src,status in CASES:
            if status is None:status=(9007199254740993%251)%256
            # Independent existing hosted emitter; same bytes are in its actual
            # executable, verified by the direct image suite.
            build("fn main(){return "+src+";}")
            data=exe.read_bytes()
            if MAC:
                p=32
                for _ in range(struct.unpack_from("<I",data,16)[0]):
                    cmd,size=struct.unpack_from("<II",data,p)
                    if cmd==25 and data[p+8:p+14]==b"__TEXT":
                        n=struct.unpack_from("<Q",data,p+112)[0];off=struct.unpack_from("<I",data,p+120)[0]
                    p+=size
                code=data[off:off+n]
            else:code=data[188:]
            assert execute()==status,src
            assert len(code)<=504
            refs.append((src,code))
        # Native parser and emitter execute as ordinary ARM64 code and compare
        # the generated output, byte for byte, against the reference payload.
        for start in range(0,len(refs),4):
            batch=refs[start:start+4];lines=[DRIVER]
            for j,(src,code) in enumerate(batch):
                lines.append(f'fn verify_{j}(){{return verify({literal(src.encode())},{literal(code)});}}')
            lines.append("fn main(){")
            for j in range(len(batch)):lines.append(f'if verify_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            build("\n".join(lines));assert execute()==0,("emitter batch",start)
        bad=[(b"",0,64,-2),(b"\0",1,64,-2),(b"\4",1,64,-2),(b"\x63",1,64,-2),
             (oracle("i64(1)"),-1,64,-2),(oracle("i64(1)"),10,64,-2),
             (oracle("i64(1)")*2,18,64,-2),(oracle("i64(1)")*33,297,64,-5),
             (oracle("i64(1)"),9,0,-4),(oracle("i64(1)"),9,4,-4)]
        lit=oracle("i64(1)")
        # A pending loop condition must contain expressions only. Each of
        # these malformed streams has a balanced stack and would previously
        # pass the linear verifier.
        malformed=[
            lit+b"\x03\x00"+bytes([38])+lit+b"\x03\x00"+lit+lit+bytes([40,46])+lit,
            bytes([38])+lit+lit+bytes([30,37])+lit+lit+bytes([40,46])+lit,
            bytes([38,38])+lit+lit+bytes([40,46])+lit+lit+bytes([40,46])+lit,
            bytes([36])+lit,
            lit+lit+bytes([30,36,36,37])+lit,
            lit+lit+bytes([30])+lit+b"\x03\x00"+bytes([37])+lit,
            bytes([38])+lit+lit+bytes([40,37])+lit,
        ]
        bad.extend((raw,len(raw),256,-2) for raw in malformed)
        lines=[DRIVER,"fn main(){"]
        for j,(raw,n,cap,status) in enumerate(bad):
            lines.append(f'if invalid({literal(raw)},i64({n}),i64({cap}),i64({status}))!=i64(0){{return i64({j+1});}}')
        lines.append("return i64(0);}")
        build("\n".join(lines));assert execute()==0,"invalid IR checks"
        # Independent raw IR: no parser is involved. Test scope joins and
        # malformed short-circuit regions even if source cannot produce them.
        put0=bytes([3,0]);get0=bytes([2,0]);cmp=lit+lit+bytes([51])
        multi=[
            (lit+lit+bytes([30])+lit+put0+bytes([37])+get0,-2,0),
            (lit+lit+bytes([30])+lit+put0+bytes([36])+get0+bytes([50,37])+lit,-2,0),
            (lit+lit+bytes([30])+lit+put0+bytes([36])+lit+put0+bytes([37])+lit,2,1),
            (bytes([38])+lit+lit+bytes([40])+lit+put0+bytes([46])+get0,-2,0),
            (cmp+bytes([57])+cmp+bytes([59]),2,0),
            (cmp+bytes([57])+cmp,-2,0),
            (lit+bytes([59]),-2,0),
            (cmp+bytes([58])+lit+put0+lit+bytes([59]),-2,0),
            (cmp+bytes([57])+lit+lit+bytes([59]),-2,0),
            (lit+bytes([50])+lit,1,0),
            (bytes([50])+lit,-2,0),
            (cmp+bytes([58])+cmp+bytes([57])+cmp+bytes([59,59]),2,0),
        ]
        lines=[DRIVER,"fn main(){"]
        for j,(raw,want,slots) in enumerate(multi):
            lines.append(f'if multi_verify({literal(raw)},i64({want}),i64({slots}))!=i64(0){{return i64({j+1});}}')
        lines.append("return i64(0);}")
        build("\n".join(lines));assert execute()==0,"multi-function verifier checks"
        print(f"PASS {len(multi)} direct multi-function IR scope and logical checks")
    print(f"PASS native emitter: {len(refs)} exact code-payload comparisons, {len(bad)} malformed/limit checks.")

if __name__=="__main__":run()
