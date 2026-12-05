import pathlib, struct, subprocess, tempfile, platform, hashlib
ROOT=pathlib.Path(__file__).resolve().parents[1]
BIN=ROOT/"bin"/("nex-darwin-arm64" if platform.system()=="Darwin" else "nex-linux-amd64")
def u(fmt,b,off): return struct.unpack_from("<"+fmt,b,off)
def check_images(d):
    elf=(d/"native-linux").read_bytes()
    mac=(d/"native-macos").read_bytes()
    obj=(d/"native.o").read_bytes()
    assert elf[:16]==b"\x7fELF\x02\x01\x01"+bytes(9)
    assert u("HHIQQQIHHHHHH",elf,16)==(2,183,1,0x400000+176,64,0,0,64,56,2,0,0,0)
    assert u("IIQQQQQQ",elf,64)==(1,5,0,0x400000,0x400000,len(elf),len(elf),65536)
    assert u("IIQQQQQQ",elf,120)==(0x6474e551,6,0,0,0,0,0,16)
    assert u("III",elf,176)==(0x94000003,0xd2800ba8,0xd4000001)
    assert u("IIIIIIII",mac,0)==(0xfeedfacf,0x100000c,0,2,11,600,0x200085,0)
    cmds=[];pos=32
    for _ in range(11):
        cmd,size=u("II",mac,pos)
        assert size>=8 and size%8==0 and pos+size<=632
        cmds.append((cmd,pos));pos+=size
    assert pos==632
    assert [x[0] for x in cmds]==[25,25,25,0x80000022,2,11,14,50,0x80000028,12,29]
    pagezero,text,linkedit=[u("16sQQQQIIII",mac,p+8) for _,p in cmds[:3]]
    assert pagezero==(b"__PAGEZERO"+bytes(6),0,2**32,0,0,0,0,0,0)
    assert text[0].rstrip(b"\0")==b"__TEXT" and text[1]==2**32
    assert text[2]==text[4] and text[2]%16384==0 and text[3]==0 and text[5:]==(5,5,1,0)
    assert linkedit[1:]==(2**32+text[2],16384,text[4],len(mac)-text[4],1,1,0,0)
    sigoff,sigsize=u("II",mac,cmds[10][1]+8)
    assert sigoff==text[4]+32 and sigoff+sigsize==len(mac)
    assert sigoff%16==sigsize%16==0
    sig=mac[sigoff:]
    magic,total,count,kind,cdpos=struct.unpack_from(">IIIII",sig,0)
    assert (magic,count,kind,cdpos)==(0xfade0cc0,1,0,20)
    assert total<=sigsize and not any(sig[total:])
    cd=sig[cdpos:total]
    magic,length,version,flags,hashoff,identoff,special,slots,limit=struct.unpack_from(">9I",cd,0)
    assert (magic,length,version,flags,hashoff,identoff,special,limit)==(0xfade0c02,len(cd),0x20400,2,101,88,0,sigoff)
    assert cd[36:40]==bytes([32,2,0,12]) and not any(cd[40:64])
    assert struct.unpack_from(">3Q",cd,64)==(0,text[4],1)
    assert cd[identoff:hashoff]==b"native-macos\0"
    assert slots==(limit+4095)//4096 and len(cd)==hashoff+slots*32
    for i in range(slots):
        assert cd[hashoff+i*32:hashoff+(i+1)*32]==hashlib.sha256(mac[i*4096:min(limit,(i+1)*4096)]).digest()
    section=u("16s16sQQIIIIIIII",mac,cmds[1][1]+72)
    assert section[0].rstrip(b"\0")==b"__text" and section[1].rstrip(b"\0")==b"__TEXT"
    assert section[2]==2**32+1024 and section[4]==1024
    assert u("QQ",mac,cmds[8][1]+8)==(1024,0)
    n=section[3]
    assert n==u("Q",obj,80)[0]
    assert elf[188:]==mac[1024:1024+n]==obj[312:312+n]
    assert not any(mac[632:1024]) and not any(mac[1024+n:text[4]])
    return elf,mac

samples=[
 ('fn main(){return i64(42);}',42),
 ('fn fib(n){if n<=i64(1){return n;}return fib(n-i64(1))+fib(n-i64(2));} fn main(){return fib(i64(12));}',144),
 ('fn sum(n,a){if n==i64(0){return a;}return sum(n-i64(1),a+n);} fn main(){return sum(i64(1000000),i64(0))%i64(251);}',136),
 ('fn main(){return i64("-9223372036854775808")%i64("-1");}',0),
 ('fn main(){return -i64(1);}',255),
 ('fn main(){let a=list();push(a,i64(19));push(a,i64(23));return pop(a)+pop(a);}',42),
 ('fn main(){let s="NEX";return i64(s[i64(1)]);}',69),
]
with tempfile.TemporaryDirectory() as tmp:
    d=pathlib.Path(tmp)
    for src,expected in samples:
        (d/"native-input.nex").write_text(src)
        for backend in ("native.nex","native_image.nex"):
            subprocess.run([BIN,"run",ROOT/"core"/backend],cwd=d,check=True)
        first=check_images(d)
        subprocess.run([BIN,"run",ROOT/"core/native_image.nex"],cwd=d,check=True)
        assert first==check_images(d)
        if platform.system()=="Darwin":
            p=d/"native-macos";p.chmod(0o755)
            subprocess.run(["/usr/bin/codesign","--verify","--strict",str(p)],check=True)
            assert subprocess.run([p]).returncode==expected
            bad=d/"tampered";changed=bytearray(p.read_bytes());changed[1024]^=1;bad.write_bytes(changed)
            assert subprocess.run(["/usr/bin/codesign","--verify","--strict",str(bad)],capture_output=True).returncode!=0
        else:
            p=d/"native-linux";p.chmod(0o755)
            assert subprocess.run(["qemu-aarch64",p]).returncode==expected
print("PASS seven deterministic direct executable cases, independent page hashes and exact object payload equivalence")

# Exercise typed programs on the same platform runner.
from native_bootstrap import run as test_bootstrap
test_bootstrap()
from native_lexer import run as test_lexer
test_lexer()

from native_parser import run as test_parser
test_parser()

from native_expr_emit import run as test_expr_emit
test_expr_emit()

from native_expr_elf import run as test_expr_elf
test_expr_elf()

from native_linux_io import run as test_linux_io
test_linux_io()

from native_program_parser import run as test_program_parser
test_program_parser()

from native_structured_control import run as test_structured_control
test_structured_control()

from native_large_unit import run as test_large_unit
test_large_unit()

from native_function_directory import run as test_function_directory
test_function_directory()

from native_multi_parser import run as test_multi_parser
test_multi_parser()

from native_multi_emit import run as test_multi_emit
test_multi_emit()
