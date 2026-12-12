"""Finite checkpoint encodings checked against independent Python IEEE decoding."""
import math
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_widen.nex").resolve()
    rng=random.Random(4628)
    fixtures=[]
    for mode,fb,eb,width in ((13,23,8,4),(14,10,5,2),(15,7,8,2)):
        em=(1<<eb)-1; fm=(1<<fb)-1
        values=[(s<<(fb+eb))|(e<<fb)|f for s in range(2) for e in range(em)
                for f in (0,1,1<<(fb-1),fm)]
        values += [b for b in (rng.getrandbits(width*8) for _ in range(256)) if (b>>fb)&em != em]
        raw=b"".join(b.to_bytes(width,"little") for b in values)
        if mode==13: want=list(struct.unpack("<"+"f"*len(values),raw))
        elif mode==14: want=list(struct.unpack("<"+"e"*len(values),raw))
        else: want=[struct.unpack("<f",struct.pack("<I",b<<16))[0] for b in values]
        if mode==13:
            want += [want[(o*2+c)*9+k] for o in range(3) for k in range(9) for c in range(2)]
        assert all(math.isfinite(x) for x in want)
        fixtures.append((mode,b"abc"+raw,want))
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"widen.bin"
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            for selector,raw,want in fixtures:
                p.write_bytes(raw); r=run(selector)
                assert r.returncode==0,(mode,selector,r.stdout[-500:],r.stderr)
                lines=r.stdout.splitlines()
                assert lines[-1]=="PASS exact checkpoint widening"
                assert list(map(float,lines[:-1]))==want,(mode,selector,len(lines),len(want))
            p.write_bytes(b"\0"*36)
            for n in range(1,9):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "weights: invalid or unsupported safetensors" in r.stderr,(mode,n,r.stderr)
            for n,width,patterns in ((9,4,(0x7f800000,0xff800000,0x7fc00001)),
                                      (10,2,(0x7c00,0xfc00,0x7e01)),
                                      (11,2,(0x7f80,0xff80,0x7fc1)),
                                      (12,4,(0x7f800000,))):
                for bits in patterns:
                    p.write_bytes(bits.to_bytes(width,"little")+b"\0"*32)
                    r=run(n)
                    assert r.returncode==1 and not r.stdout and "weights: invalid or unsupported safetensors" in r.stderr,(mode,n,bits,r.stderr)
    print(f"PASS exact widening: {sum(len(f[2]) for f in fixtures)} reference values; 18 refusals")
if __name__=="__main__": main()
