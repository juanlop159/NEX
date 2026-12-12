"""Native NEX-0 range I/O, compared with Python byte slicing."""
import hashlib
import random

def check(bn,nexc,work):
    exe=work/"nexrange"
    r=bn.compile_program(nexc,bn.HOST_TARGET,exe,[bn.BOOT/"range_io.nex"])
    assert r.returncode==0,(r.stdout,r.stderr)
    rng=random.Random(62417)
    data=rng.randbytes(196733)
    path=work/"range fixture.bin"
    path.write_bytes(data)
    cases=[(0,0),(0,1),(0,65536),(65535,3),(65536,65537),
           (len(data)-1,1),(len(data),0),(0,len(data))]
    for _ in range(24):
        a=rng.randrange(len(data)+1); b=rng.randrange(a,len(data)+1)
        cases.append((a,b-a))
    for a,n in cases:
        r=bn.run_native(exe,path,a,n,cwd=work)
        assert r.returncode==0 and r.stderr==b"" and r.stdout==data[a:a+n],(a,n,r.returncode,r.stderr)
    bad=[
        ((path,),2,b"usage:"),
        ((path,-1,1),2,b"invalid argument"),
        ((path,0,-1),2,b"invalid argument"),
        ((path,"1x",1),2,b"invalid argument"),
        ((path,"",1),2,b"invalid argument"),
        ((path,274877906945,0),2,b"invalid argument"),
        ((path,0,8388609),2,b"invalid argument"),
        ((path,"9223372036854775808",0),2,b"invalid argument"),
        ((work/"absent.bin",0,1),4,b"open failed"),
        ((path,len(data),1),5,b"unexpected EOF"),
        ((path,len(data)+1,0),5,b"unexpected EOF"),
        ((path,len(data)-2,3),5,b"unexpected EOF"),
    ]
    for args,code,diagnostic in bad:
        r=bn.run_native(exe,*args,cwd=work)
        assert r.returncode==code and r.stdout==b"" and diagnostic in r.stderr,(args,r.returncode,r.stdout,r.stderr)
    # An 8 MiB range crosses mapping granules and exercises exact reading.
    large=work/"range-large.bin"
    payload=bytes(range(256))*32769
    large.write_bytes(payload)
    r=bn.run_native(exe,large,123,8388608,cwd=work)
    assert r.returncode==0 and r.stderr==b"" and len(r.stdout)==8388608
    assert hashlib.sha256(r.stdout).digest()==hashlib.sha256(payload[123:123+8388608]).digest()
    # Sparse file: no multi-gigabyte allocation or sequential scan.
    # Exercise signed 64-bit offsets beyond 32-bit and across a hole.
    sparse=work/"sparse-weights.bin"
    offset=(1<<32)+65533
    marker=b"nex-range-64-bit"
    with sparse.open("wb") as f:
        f.seek(offset)
        f.write(marker)
    for a,n,want in ((offset,len(marker),marker),(offset-3,6,bytes(3)+marker[:3]),
                     (offset+len(marker),0,b"")):
        r=bn.run_native(exe,sparse,a,n,cwd=work)
        assert r.returncode==0 and r.stderr==b"" and r.stdout==want,(a,n,r.returncode,r.stderr)
    r=bn.run_native(exe,sparse,offset+len(marker)+1,0,cwd=work)
    assert r.returncode==5 and r.stdout==b"" and b"unexpected EOF" in r.stderr
    print(f"PASS bounded native range I/O: {len(cases)+4} byte-exact ranges, {len(bad)+1} refusals with empty stdout")

    # Integrate the real native range reader with the NEX header/chunk API.
    # The sparse F32 bulk region is never read or allocated in full.
    from weights_check import checkpoint, ent
    import pathlib
    import struct
    import subprocess
    header=checkpoint({"tail":ent("BF16",[4],4294967300,4294967308),
                       "bulk":ent("F32",[1073741825],0,4294967300)},b"")
    model=work/"sparse-model.safetensors"
    tail=struct.pack("<4H",0x3f80,0xc000,1,0x4000)
    with model.open("wb") as f:
        f.write(header)
        f.seek(len(header)+4294967300)
        f.write(tail)
    size=model.stat().st_size
    src=bn.ROOT/"tests"/"image_external"/"range_bridge.nex"
    def extract(offset,count,dest):
        r=bn.run_native(exe,model,offset,count,cwd=work)
        assert r.returncode==0 and r.stderr==b"" and len(r.stdout)==count,(offset,count,r.stderr)
        (work/dest).write_bytes(r.stdout)
        return r.stdout
    def host(mode,selector):
        r=subprocess.run([bn.NEX,mode,str(src),str(selector),str(size)],cwd=work,
                         capture_output=True,text=True,timeout=120)
        assert r.returncode==0,(mode,selector,r.stdout,r.stderr)
        return r.stdout.splitlines()
    assert extract(0,8,"range-prefix.bin")==header[:8]
    for mode in ("run","interpret"):
        n=int(float(host(mode,0)[0]))
        assert n==len(header)-8
        assert extract(0,8+n,"range-header.bin")==header
        offsets=host(mode,1)
        assert len(offsets)==2
        start,count=map(lambda x:int(float(x)),offsets)
        assert (start,count)==(len(header)+4294967302,4)
        assert extract(start,count,"range-payload.bin")==tail[2:6]
        values=host(mode,2)
        assert values[-1]=="PASS sparse checkpoint extracted and decoded"
        assert list(map(float,values[:-1]))==[-2.,2.**-133]
    print("PASS actual sparse Safetensors range extraction -> hosted/reference chunk decoding; >4 GiB logical offset")
