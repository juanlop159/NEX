"""Independent exact-rational convolution fixture; no external dependencies."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from weights_check import checkpoint, ent

def fixture():
    raw=[((i*7)%29-14)/32 for i in range(54)]
    f32=struct.pack("<54f",*raw)
    f16=struct.pack("<54e",*raw)
    return checkpoint({"conv.weight":ent("F32",[3,2,3,3],0,len(f32)),
                       "half.weight":ent("F16",[3,2,3,3],len(f32),len(f32)+len(f16))},
                      f32+f16)

def expected():
    raw=[Fraction((i*7)%29-14,32) for i in range(54)]
    bias=[Fraction(1,8),Fraction(-1,4),Fraction(1,16)]
    result=[]
    for h in range(1,5):
        for w in range(1,6):
            x=[Fraction((i*17+h*7+w*11)%31-15,16) for i in range(h*w*2)]
            for y in range(h):
                for xx in range(w):
                    for c in range(3):
                        acc=bias[c]
                        for iy in range(max(0,y-1),min(h,y+2)):
                            for ix in range(max(0,xx-1),min(w,xx+2)):
                                for ch in range(2):
                                    wi=((c*2+ch)*3+iy-y+1)*3+ix-xx+1
                                    acc+=x[(iy*w+ix)*2+ch]*raw[wi]
                        result.append(float(acc))
    return result

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("taesd_kernels.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"taesd-kernels.safetensors").write_bytes(fixture())
        fp=pathlib.Path(tmp)/"taesd-f32.bin"
        # All finite exponent classes, both signs, four fraction patterns.
        bits=[(sign<<31)|(ex<<23)|fraction for ex in range(255)
              for sign in (0,1) for fraction in (0,1,0x400000,0x7fffff)]
        raw=struct.pack("<"+"I"*len(bits),*bits)
        for mode,prefix in variants:
            fp.write_bytes(raw)
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS TAESD direct weight decoding and specialized convolution",(mode,lines)
            got=list(map(float,lines[:-1]))
            assert got==want,(mode,len(got),len(want),next(((i,a,b) for i,(a,b) in enumerate(zip(got,want)) if a!=b),None))
            for n in (1,2):
                r=run(n)
                assert r.returncode==1 and "weights: invalid or unsupported safetensors" in r.stderr,(mode,n,r.stderr)
            for bits in (0x7f800000,0xff800000,0x7fc00001):
                fp.write_bytes(struct.pack("<I",bits))
                r=run(3)
                assert r.returncode==1 and "weights: invalid or unsupported safetensors" in r.stderr,(mode,bits,r.stderr)
    print(f"PASS 2040 finite F32 patterns and three nonfinite refusals")
    print(f"PASS TAESD kernels: {len(want)} exact dyadic outputs; 20 shapes; 2 checkpoint refusals")

if __name__=="__main__": main()
