"""Range-backed GEMM with exact rational outputs and malformed checkpoint cases."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from weights_check import checkpoint, ent

def fixture():
    values=[((i*11)%23-11)/16 for i in range(85)]
    raw32=struct.pack("<85f",*values)
    raw16=struct.pack("<85e",*values)
    bf16=b"".join(struct.pack("<H",struct.unpack("<I",struct.pack("<f",v))[0]>>16) for v in values)
    header={}; payload=bytearray()
    for name,dtype,shape,data in (
        ("f32","F32",[17,5],raw32),("f16","F16",[17,5],raw16),
        ("bf16","BF16",[17,5],bf16),("transposed","F32",[5,17],raw32),
        ("bad","F32",[17,5],raw32[:-4]+struct.pack("<I",0x7fc00001)),
    ):
        start=len(payload); payload.extend(data)
        header[name]=ent(dtype,shape,start,len(payload))
    return checkpoint(header,payload)

def expected():
    x=[Fraction((i*7)%19-9,8) for i in range(51)]
    w=[Fraction((i*11)%23-11,16) for i in range(85)]
    return [float(sum(x[r*17+t]*w[t*5+c] for t in range(17)))
            for r in range(3) for c in range(5)]*15

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("range_matmul.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"range-matmul.safetensors").write_bytes(fixture())
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=120)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS range-backed matrix multiplication",(mode,lines[-1:])
            assert list(map(float,lines[:-1]))==want,(mode,lines)
            for n,diag in ((1,"assert"),(2,"assert"),(3,"weights: invalid or unsupported safetensors"),
                           (4,"weights: invalid or unsupported safetensors"),(5,"weights: invalid or unsupported safetensors"),
                           (6,"tensor_tile: shape or work limit"),(7,"tensor_tile: aliased output"),
                           (8,"tensor_tile: invalid dimensions"),(9,"tensor_tile: nonfinite or unbounded input"),
                           (10,"tensor_tile: invalid accumulator")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and diag in r.stderr,(mode,n,r.stdout,r.stderr)
    print("PASS range-backed GEMM: 225 exact outputs across 3 dtypes and 5 tile sizes, scalar/SIMD parity, 10 refusals")

if __name__=="__main__": main()
