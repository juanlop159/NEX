"""Independent rational spatial operator oracle with original OIHW weights."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from weights_check import checkpoint,ent

def fixture():
    p={"down.weight":([2,2,3,3],[F((i*7)%19-9,16) for i in range(36)]),
       "down.bias":([2],[F(1,8),F(-1,4)]),
       "short.weight":([3,2,1,1],[F((i*3)%7-3,8) for i in range(6)]),
       "short.bias":([3],[F(0),F(1,8),F(-1,8)])}
    header={}; payload=bytearray()
    for n,(shape,values) in p.items():
        start=len(payload); payload.extend(struct.pack("<"+"f"*len(values),*map(float,values)))
        header[n]=ent("F32",shape,start,len(payload))
    x=[F(i-12,8) for i in range(24)]
    y=[]
    for xx in range(3):
        for co in range(2):
            acc=p["down.bias"][1][co]
            for ci in range(2):
                for ky in range(3):
                    for kx in range(3):
                        ix=2*xx+kx
                        if ky<2 and ix<6: acc+=x[(ky*6+ix)*2+ci]*p["down.weight"][1][((co*2+ci)*3+ky)*3+kx]
            y.append(acc)
    z=[y[(xx//2)*2+c] for yy in range(2) for xx in range(6) for c in range(2)]
    cat=[v for i in range(12) for v in x[2*i:2*i+2]+z[2*i:2*i+2]]
    short=[p["short.bias"][1][co]+sum(x[i*2+ci]*p["short.weight"][1][co*2+ci] for ci in range(2)) for i in range(12) for co in range(3)]
    return checkpoint(header,payload),list(map(float,y+z+cat+short))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("unet_spatial.nex").resolve()
    data,want=fixture()
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"unet-spatial.safetensors").write_bytes(data)
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS U-Net spatial operators" and list(map(float,lines[:-1]))==want,(mode,lines,want)
            for n in range(1,4):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS U-Net spatial: {len(want)} exact values, three refusals")
if __name__=="__main__": main()
