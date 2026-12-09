"""Independent F16-checkpoint-to-RGB decoder oracle."""
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

SPECS=[("gain",(2,)),("bias",(2,)),("conv",(3,2,3,3,2)),("cb",(3,)),("proj",(3,12)),("pb",(12,))]
def fixture():
    header={}; payload=bytearray(); params={}
    for i,(name,shape) in enumerate(SPECS):
        n=math.prod(shape)
        values=[1+j/4 if name=="gain" else ((i*5+j*3)%17-8)/64 for j in range(n)]
        start=len(payload)
        payload.extend(struct.pack("<"+"e"*n,*values))
        header[name]=ent("F16",shape,start,len(payload))
        params[name]=values
    return checkpoint(header,payload),params

def reference(p):
    x=[((i*7)%19-9)/8 for i in range(16)]
    a=[]
    for t in range(2):
        frame=x[t*8:t*8+8]
        mean=math.fsum(frame)/8
        std=math.sqrt(math.fsum((v-mean)**2 for v in frame)/8+1e-5)
        a.extend((v-mean)/std*p["gain"][j%2]+p["bias"][j%2] for j,v in enumerate(frame))
    # Independent gather: iterate source positions and infer each filter offset.
    result=[0.]*96
    for t in range(2):
        for y in range(2):
            for xx in range(2):
                hidden=[]
                for c in range(3):
                    terms=[]
                    for st in range(t+1):
                        for sy in range(2):
                            for sx in range(2):
                                for ch in range(2):
                                    wi=((((c*2+st-t+1)*3+sy-y+1)*3+sx-xx+1)*2+ch)
                                    terms.append(a[((st*2+sy)*2+sx)*2+ch]*p["conv"][wi])
                    z=math.fsum(terms)+p["cb"][c]
                    hidden.append(z/(1+math.exp(-z)))
                for dy in range(2):
                    for dx in range(2):
                        for c in range(3):
                            j=(dy*2+dx)*3+c
                            v=math.fsum(hidden[k]*p["proj"][k*12+j] for k in range(3))+p["pb"][j]
                            result[((t*4+y*2+dy)*4+xx*2+dx)*3+c]=v
    return result

def main(command=None):
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("latent_decoder.nex").resolve()
    data,p=fixture(); want=reference(p)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"decoder-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            def run(n):
                return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS causal latent decoder",(mode,lines)
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
            for n in (1,2,3):
                bad=run(n)
                assert bad.returncode==1 and "assert" in bad.stderr.lower(),(mode,n,bad.returncode,bad.stderr)
    print("PASS causal F16 latent decoder: 96 output activations and 3 refusals on all selected paths")

if __name__=="__main__":
    main()
