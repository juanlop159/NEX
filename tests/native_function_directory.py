"""Directory byte-layout conformance; generated drivers run as native ARM64."""
import pathlib, shutil, struct, subprocess, tempfile
from native_bootstrap import BIN, ROOT, MAC
from native_parser import literal

# Expected spans are derived from separately specified declarations,
# not from the directory scanner or the compiler.
def fixture(parts):
    src=b""
    want=b""
    for prefix,name,params,body,arity in parts:
        prefix,name,params,body=map(str.encode,(prefix,name,params,body))
        start=len(src)+len(prefix)
        a=start+3
        b=a+len(name)
        brace=b+len(params)
        end=brace+len(body)
        want+=struct.pack("<5HBB",a,b,start,brace,end,arity,0)
        src+=prefix+b"fn "+name+params+body
    return src,want,len(parts)

VALID=[
 fixture([("","main","()","{return i64(42);}",0)]),
 fixture([("# first\n","twice","(x:i64):i64 ","{return x+x;}",1),
          ("\n","main","() ","{return twice(i64(21));}",0)]),
 fixture([("","main","():i64","{return other(i64(7),i64(6));}",0),
          ("\n# braces: }\n","other","(a:i64,b:i64)","{if a>b{a=b;} return a*b;}",2)]),
 fixture([("","main","()","{let x=\"}\"; # }\n return i64(0);}",0)]),
 fixture([("","main","()","{}",0)]+[("\n","f"+str(i),"()","{}",0) for i in range(7)]),
 fixture([("","main","()","{}",0)]+[("\n","f"+str(i),"()","{}",0) for i in range(15)]),
 fixture([("","main","()","{}",0)]+[("\n","f"+str(i),"()","{}",0) for i in range(31)]),
 fixture([("#"+"x"*260+"\n","main","()","{}",0)]),
]
BAD=[
 (b"",96,-2),(b"fn f(){}",96,-2),(b"fn main(x:i64){}",96,-2),
 (b"fn main(){} fn main(){}",96,-2),(b"fn main(){} fn f(x:i64,x:i64){}",96,-2),
 (b"fn main(){} fn f(x){}",96,-2),(b"fn main():bool{}",96,-2),
 (b"fn main(){",96,-2),(b'fn main(){"unterminated',96,-1),
 (b"fn main(){} extra",96,-2),(b"fn i64(){} fn main(){}",96,-2),
 (b"fn main(){}",11,-4),
 (b"fn main(){}"+b"".join(b" fn f"+str(i).encode()+b"(){}" for i in range(8)),96,-4),
 (b"fn main(){}"+b"".join(b" fn f"+str(i).encode()+b"(){}" for i in range(16)),192,-4),
 (b"fn main(){}"+b"".join(b" fn f"+str(i).encode()+b"(){}" for i in range(32)),396,-5),
 (b"fn main(){} fn f("+b",".join(b"x"+str(i).encode()+b":i64" for i in range(9))+b"){}",96,-5),
]
DRIVER=r'''
use "native_function_directory.nex";
fn check_table(src:bytes,want:string,cap:i64,status:i64):i64 {
 let table=byte_buffer(cap);let got=native_function_directory(src,i64(len(src)),table);
 if got!=status {return i64(1);}
 if got>=i64(0) {
  if got*i64(12)!=i64(len(want)) {return i64(2);}
  let i=i64(0);while i<i64(len(want)) {if table[i]!=i64(want[i]) {return i64(3);}i=i+i64(1);}
  i=i64(0);while i<got {
   let a=nd_u16(table,i*i64(12));let b=nd_u16(table,i*i64(12)+i64(2));
   if native_find_function(src,i64(len(src)),table,got,a,b)!=i {return i64(4);}
   i=i+i64(1);
  }
  # Corrupt the final name span. Lookup must reject even a preceding match.
  let a=nd_u16(table,i64(0));let b=nd_u16(table,i64(2));
  nd_put16(table,(got-i64(1))*i64(12)+i64(2),i64(65535));
  if native_find_function(src,i64(len(src)),table,got,a,b)!=i64(-2) {return i64(5);}
 }
 return i64(0);
}
fn check(raw:string,want:string,cap:i64,status:i64):i64 {
 let src=byte_buffer(i64(len(raw)));let i=i64(0);
 while i<i64(len(raw)) {src[i]=i64(raw[i]);i=i+i64(1);}
 return check_table(src,want,cap,status);
}
'''
def run():
    cases=[(src,want,384,count) for src,want,count in VALID]
    cases.extend((src,b"",cap,status) for src,cap,status in BAD)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f in ("native_function_directory.nex","native_parser.nex","native_lexer.nex"):
            shutil.copy(ROOT/"core"/f,d)
        for start in range(0,len(cases),5):
            batch=cases[start:start+5]
            lines=[DRIVER]
            for j,(raw,want,cap,status) in enumerate(batch):
                lines.append(f'fn case_{j}(){{return check({literal(raw)},{literal(want)},i64({cap}),i64({status}));}}')
            lines.append("fn main(){")
            for j in range(len(batch)):
                lines.append(f'if case_{j}()!=i64(0){{return i64({start+j+1});}}')
            lines.append("return i64(0);}")
            (d/"native-input.nex").write_text("\n".join(lines))
            subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
            exe=d/("native-macos" if MAC else "native-linux")
            exe.chmod(0o755)
            if MAC:subprocess.run(["codesign","--verify","--strict",exe],check=True)
            r=subprocess.run([exe] if MAC else ["qemu-aarch64",exe],cwd=d,timeout=20)
            assert r.returncode==0,(r.returncode,cases[r.returncode-1] if 1<=r.returncode<=len(cases) else "trap")
            exe.unlink()
    print(f"PASS native function directory: {len(VALID)} exact directories, {len(BAD)} negative cases, lookup and corrupted spans")

if __name__=="__main__":run()
