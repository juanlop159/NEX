"""End-to-end native expression -> ELF bytes, checked against a separate layout oracle."""
import pathlib
import shutil
import struct
import subprocess
import tempfile
from native_bootstrap import BIN, ROOT, MAC
from native_parser import literal

CASES=[("i64(42)",42),("i64(1)+i64(2)*i64(3)",7),("i64(-42)",214),
       ("i64(18)/i64(3)%i64(5)",1),
       ('i64("-9223372036854775808")%i64("-1")',0)]
def oracle(code):
    size=188+len(code)
    ident=b"\x7fELF\x02\x01\x01"+bytes(9)
    header=struct.pack("<16sHHIQQQIHHHHHH",ident,2,183,1,0x400000+176,64,0,0,64,56,2,0,0,0)
    load=struct.pack("<IIQQQQQQ",1,5,0,0x400000,0x400000,size,size,65536)
    stack=struct.pack("<IIQQQQQQ",0x6474e551,6,0,0,0,0,0,16)
    return header+load+stack+struct.pack("<III",0x94000003,0xd2800ba8,0xd4000001)+code

DRIVER=r'''
use "native_expr_elf.nex";
fn check_out(src:bytes,want:string,cap:i64,expected:i64):i64 {
 let out=byte_buffer(cap);let i=i64(0);
 while i<cap {out[i]=i64(255);i=i+i64(1);}
 let n=native_compile_elf(src,out);if n!=expected {return i64(1);}
 if n>=i64(0) {
  if n!=i64(len(want)) {return i64(2);}
  i=i64(0);while i<n {if out[i]!=i64(want[i]) {return i64(3);}i=i+i64(1);}
  # A second build into the same buffer must yield the same exact file.
  if native_compile_elf(src,out)!=n {return i64(4);}
  i=i64(0);while i<n {if out[i]!=i64(want[i]) {return i64(5);}i=i+i64(1);}
 }
 return i64(0);
}
fn check(src:string,want:string,cap:i64,expected:i64):i64 {
 let b=byte_buffer(i64(len(src)));let i=i64(0);
 while i<i64(len(src)) {b[i]=i64(src[i]);i=i+i64(1);}
 return check_out(b,want,cap,expected);
}
'''
def run():
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_lexer.nex","native_parser.nex","native_expr_emit.nex","native_expr_elf.nex"):
            shutil.copy(ROOT/"core"/f,d)
        exe=d/("native-macos" if MAC else "native-linux")
        def build(src):
            (d/"native-input.nex").write_text(src)
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe.chmod(0o755)
            if MAC:subprocess.run(["codesign","--verify","--strict",exe],check=True)
        def execute():
            status=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d).returncode
            exe.unlink();return status
        refs=[]
        for expr,status in CASES:
            build("fn main(){return "+expr+";}")
            raw=(d/"native-linux").read_bytes()
            expected=oracle(raw[188:])
            assert expected==raw
            assert execute()==status
            refs.append((expr,expected,len(expected),len(expected)))
        refs.extend([("i64(42)",b"",187,-4),("i64(42)",b"",0,-4),
                     ("i64(1)+",b"",504,-2),('i64("9223372036854775808")',b"",504,-3)])
        for start in range(0,len(refs),3):
            batch=refs[start:start+3];lines=[DRIVER]
            for j,(src,want,cap,status) in enumerate(batch):
                lines.append(f'fn case_{j}(){{return check({literal(src.encode())},{literal(want)},i64({cap}),i64({status}));}}')
            lines.append("fn main(){")
            for j in range(len(batch)):lines.append(f'if case_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            build("\n".join(lines));assert execute()==0,("ELF batch",start)
    print(f"PASS native ELF pipeline: {len(CASES)} complete image comparisons, 4 error checks, deterministic output.")

if __name__=="__main__":run()
