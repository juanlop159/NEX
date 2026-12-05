import pathlib, struct, subprocess, tempfile, platform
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
    assert u("IIIIIIII",mac,0)==(0xfeedfacf,0x100000c,0,2,10,584,0x200085,0)
    cmds=[];pos=32
    for _ in range(10):
        cmd,size=u("II",mac,pos)
        assert size>=8 and size%8==0 and pos+size<=616
        cmds.append((cmd,pos));pos+=size
    assert pos==616
    assert [x[0] for x in cmds]==[25,25,25,0x80000022,2,11,14,50,0x80000028,12]
    pagezero,text,linkedit=[u("16sQQQQIIII",mac,p+8) for _,p in cmds[:3]]
    assert pagezero==(b"__PAGEZERO"+bytes(6),0,2**32,0,0,0,0,0,0)
    assert text[0].rstrip(b"\0")==b"__TEXT" and text[1]==2**32
    assert text[2]==text[4] and text[2]%16384==0 and text[3]==0 and text[5:]==(5,5,1,0)
    assert linkedit[1:]==(2**32+text[2],16384,text[4],24,1,1,0,0)
    assert len(mac)==text[4]+24
    section=u("16s16sQQIIIIIIII",mac,cmds[1][1]+72)
    assert section[0].rstrip(b"\0")==b"__text" and section[1].rstrip(b"\0")==b"__TEXT"
    assert section[2]==2**32+1024 and section[4]==1024
    assert u("QQ",mac,cmds[8][1]+8)==(1024,0)
    n=section[3]
    assert n==u("Q",obj,80)[0]
    assert elf[188:]==mac[1024:1024+n]==obj[312:312+n]
    assert not any(mac[616:1024]) and not any(mac[1024+n:text[4]])
    return elf,mac

samples=[
 ('fn main(){return i64(42);}',42),
 ('fn fib(n){if n<=i64(1){return n;}return fib(n-i64(1))+fib(n-i64(2));} fn main(){return fib(i64(12));}',144),
 ('fn sum(n,a){if n==i64(0){return a;}return sum(n-i64(1),a+n);} fn main(){return sum(i64(1000000),i64(0))%i64(251);}',136),
 ('fn main(){return i64("-9223372036854775808")%i64("-1");}',0),
 ('fn main(){return -i64(1);}',255),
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
            subprocess.run(["/usr/bin/codesign","--force","--sign","-",str(p)],check=True)
            subprocess.run(["/usr/bin/codesign","--verify","--strict",str(p)],check=True)
            assert subprocess.run([p]).returncode==expected
        else:
            p=d/"native-linux";p.chmod(0o755)
            assert subprocess.run(["qemu-aarch64",p]).returncode==expected
print("PASS five deterministic direct executable cases and exact object payload equivalence")
