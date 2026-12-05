"""Native frontend conformance: exact postfix bytes, independently produced by Python AST."""
import ast
import pathlib
import shutil
import struct
import subprocess
import tempfile
from native_bootstrap import BIN, ROOT, MAC

OPS={ast.Add:4,ast.Sub:5,ast.Mult:6,ast.Div:7,ast.Mod:8}

def oracle(src):
    def visit(n):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="i64" and len(n.args)==1:
            val=int(ast.literal_eval(n.args[0]))
            return b"\0"+struct.pack("<q",val)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
            return visit(n.operand)+bytes([9])
        if isinstance(n,ast.BinOp) and type(n.op) in OPS:
            return visit(n.left)+visit(n.right)+bytes([OPS[type(n.op)]])
        raise AssertionError(ast.dump(n))
    return visit(ast.parse(src,mode="eval").body)

def literal(raw):
    return '"' + ''.join(f'\\x{b:02x}' for b in raw) + '"'

VALID=[
 'i64(0)','i64(-42)','i64("9223372036854775807")','i64("-9223372036854775808")',
 'i64("+42")','i64(9007199254740991)','i64(-9007199254740991)',
 'i64(1)+i64(2)*i64(3)','(i64(1)+i64(2))*i64(3)',
 'i64(9)-i64(3)-i64(1)','i64(18)/i64(3)%i64(5)',
 '-(-i64(5)+i64(2))','---i64(7)','i64("0")+i64("19") # comment',
 '('*32+'i64(42)'+')'*32,
]
INVALID=[
 ('',-2),('i64()',-2),('i64(1.0)',-2),('i64(1e2)',-2),('i64("x")',-2),
 ('i64("9223372036854775808")',-3),('i64("-9223372036854775809")',-3),
 ('i64(9007199254740992)',-3),('i64(-9007199254740992)',-3),
 ('i64("unterminated',-1),('i64(1)+',-2),('i64(1) i64(2)',-2),
 ('(i64(1)',-2),('i64(1))',-2),('x',-2),
 ('('*33+'i64(42)'+')'*33,-5),
]
def cases():
    for src in VALID:
        expected=oracle(src)
        yield src,expected,len(expected),len(expected)
    for src,status in INVALID:
        yield src,b"",256,status
    yield 'i64(42)',b"",8,-4
    yield 'i64(42)',b"",0,-4
    yield 'i64(1)+i64(2)',b"",18,-4

DRIVER=r'''
use "native_parser.nex";
fn verify_out(src:bytes,want:string,cap:i64,status:i64):i64 {
 let out=byte_buffer(cap);let got=native_parse_expr(src,out);
 if got!=status {return i64(1);}
 if got>=i64(0) {
  if got!=i64(len(want)) {return i64(2);}
  let i=i64(0);while i<got {if out[i]!=i64(want[i]) {return i64(3);}i=i+i64(1);}
 }
 return i64(0);
}
fn verify(src:string,want:string,cap:i64,status:i64):i64 {
 let b=byte_buffer(i64(len(src)));let i=i64(0);
 while i<i64(len(src)) {b[i]=i64(src[i]);i=i+i64(1);}
 return verify_out(b,want,cap,status);
}
'''
def run():
    tests=list(cases())
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_parser.nex","native_lexer.nex"):
            shutil.copy(ROOT/"core"/f,d)
        # Keep each fixture's source and expected bytes in its own frame.
        # Batch compilation, then check each exact expected output in ARM64 code.
        for start in range(0,len(tests),8):
            batch=tests[start:start+8]
            lines=[DRIVER]
            for j,(src,want,cap,status) in enumerate(batch):
                lines.append(f'fn case_{j}(){{return verify({literal(src.encode())},{literal(want)},i64({cap}),i64({status}));}}')
            lines.append("fn main(){")
            for j in range(len(batch)):
                lines.append(f'if case_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            (d/"native-input.nex").write_text("\n".join(lines))
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe=d/("native-macos" if MAC else "native-linux")
            exe.chmod(0o755)
            if MAC: subprocess.run(["codesign","--verify","--strict",exe],check=True)
            result=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d).returncode
            assert result==0,(result,tests[result-1] if 1<=result<=len(tests) else "trap")
            exe.unlink()
    print(f"PASS native expression parser: {len(VALID)} exact postfix comparisons, {len(tests)-len(VALID)} error/capacity checks.")

if __name__=="__main__":
    run()
