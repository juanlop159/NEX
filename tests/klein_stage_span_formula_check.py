"""Independent IEEE754 bit oracle; no NEX runtime or weights required."""
import math
import struct

def decode(raw,powers):
    lo=raw[0]+256*raw[1]+65536*raw[2]+16777216*raw[3]
    hi=raw[4]+256*raw[5]+65536*raw[6]+16777216*raw[7]
    ex=(hi//1048576)%2048
    if ex>=2047:raise ValueError("nonfinite")
    fraction=((hi%1048576)*4294967296+lo)/4503599627370496
    if ex>0:fraction=1+fraction
    v=fraction*powers[ex]
    if hi>=2147483648:v=-v
    if abs(v)>1e100:raise ValueError("magnitude")
    return v

def main():
    if not __debug__:raise SystemExit("assertions required")
    powers=[math.ldexp(1.,max(1,e)-1023) for e in range(2047)]
    seed=7419
    def next_word():
        nonlocal seed
        seed=(seed*1664525+1013904223)&0xffffffff
        return seed
    accepted=refused=0
    for ex in range(2048):
        for sign in (0,1):
            for k in range(16):
                lo=0 if k==0 else 1 if k==1 else 0xffffffff if k==2 else next_word()
                frac=0 if k<2 else 0xfffff if k==2 else next_word()&0xfffff
                hi=sign*2147483648+ex*1048576+frac
                raw=struct.pack("<II",lo,hi)
                expected=struct.unpack("<d",raw)[0]
                valid=math.isfinite(expected) and abs(expected)<=1e100
                try:got=decode(raw,powers)
                except ValueError:
                    assert not valid
                    refused+=1
                else:
                    assert valid and struct.pack("<d",got)==raw
                    accepted+=1
    assert (accepted,refused)==(43368,22168)
    print("PASS IEEE754 span formula",accepted,"exact",refused,"refused")
if __name__=="__main__":main()
