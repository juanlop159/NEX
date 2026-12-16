"""Exhaustive 16-bit exponent tests and exact packed byte corruption controls."""
import random
import statistics
import struct
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from feature_major_bytes import finite_lanes,row_matches,WIDTH

MASK={"F32":0x7f800000,"BF16":0x7f80,"F16":0x7c00}
def old_finite(raw,dtype):
    return all(bits&MASK[dtype]!=MASK[dtype] for (bits,) in struct.iter_unpack("<I" if dtype=="F32" else "<H",raw))

def old_row(data,want,w,o,j):
    return b"".join(data[(k*o+j)*w:(k*o+j+1)*w] for k in range(len(want)//w))==want

def main():
    if not __debug__:raise SystemExit("assertions required")
    rng=random.Random(2917);words=0;mutations=0
    for dtype in ("F16","BF16"):
        for bits in range(65536):
            raw=struct.pack("<H",bits)
            assert finite_lanes(raw,dtype)==old_finite(raw,dtype);words+=1
    for sign in (0,1):
        for ex in range(256):
            for frac in (0,1,0x7fffff,rng.getrandbits(23)):
                raw=struct.pack("<I",sign<<31|ex<<23|frac)
                assert finite_lanes(raw,"F32")==old_finite(raw,"F32");words+=1
    for dtype,w in WIDTH.items():
        raw=b"\0"*(w*31)
        for i in range(31):
            bad=struct.pack("<I" if w==4 else "<H",MASK[dtype])
            mixed=raw[:i*w]+bad+raw[(i+1)*w:]
            assert not finite_lanes(mixed,dtype)
        assert finite_lanes(raw,dtype)
        try:finite_lanes(b"\0",dtype)
        except ValueError:pass
        else:raise AssertionError("partial word accepted")
        for o,i in ((1,1),(3,5),(7,11)):
            src=bytes(rng.randrange(256) for _ in range(o*i*w))
            packed=b"".join(src[(j*i+k)*w:(j*i+k+1)*w] for k in range(i) for j in range(o))
            rows=[src[j*i*w:(j+1)*i*w] for j in range(o)]
            assert all(row_matches(packed,row,w,o,j) for j,row in enumerate(rows))
            for at in range(len(packed)):
                bad=bytearray(packed);bad[at]^=1
                matches=[row_matches(bad,row,w,o,j) for j,row in enumerate(rows)]
                assert matches==[j!=(at//w)%o for j in range(o)]
                mutations+=1
    print("PASS",words,"exponent words;",mutations,"individual byte mutations")
    # Representative bounded slab, not a model or a disk benchmark.
    o,i,w=3072,128,2
    source=struct.pack("<H",0x3f80)*(o*i)
    rows=[source[j*i*w:(j+1)*i*w] for j in range(o)]
    packed=source
    def baseline():
        assert old_finite(packed,"BF16")
        assert all(old_row(packed,row,w,o,j) for j,row in enumerate(rows))
    def lanes():
        assert finite_lanes(packed,"BF16")
        assert all(row_matches(packed,row,w,o,j) for j,row in enumerate(rows))
    times={"reference":[],"lanes":[]}
    for name,fn in (("reference",baseline),("lanes",lanes),("lanes",lanes),("reference",baseline),("reference",baseline),("lanes",lanes)):
        start=time.perf_counter();fn();times[name].append(time.perf_counter()-start)
    print("Slab",len(packed),"bytes",times,"median ratio",statistics.median(times["reference"])/statistics.median(times["lanes"]))
if __name__=="__main__":main()
