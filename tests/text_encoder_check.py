"""Independent checkpoint-backed causal text encoder oracle (synthetic weights)."""
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

SPECS=[("token.weight",(258,4)),("position.weight",(8,4))]
SPECS += [(f"{name}.{part}",(4,)) for name in ("ln1","ln2","final") for part in ("gain","bias")]
SPECS += [(f"{name}.{part}",shape) for name in ("q","k","v","o") for part,shape in (("w",(4,4)),("b",(4,)))]
SPECS += [("fc1.w",(4,6)),("fc1.b",(6,)),("fc2.w",(6,4)),("fc2.b",(4,))]

def fixture():
    header={}; payload=bytearray(); params={}
    for i,(name,shape) in enumerate(SPECS):
        values=[1+((j+i)%5-2)/16 if name.endswith(".gain") else ((i*11+j*7)%29-14)/32 for j in range(math.prod(shape))]
        data=struct.pack("<"+"e"*len(values),*values)
        start=len(payload); payload.extend(data)
        header[name]=ent("F16",list(shape),start,len(payload)); params[name]=values
    return checkpoint(header,payload),params

def reference(p,ids):
    x=[[p["token.weight"][token*4+j]+p["position.weight"][i*4+j] for j in range(4)] for i,token in enumerate(ids)]
    def norm(x,name):
        out=[]
        for row in x:
            mean=math.fsum(row)/4
            den=math.sqrt(math.fsum((v-mean)**2 for v in row)/4+1e-5)
            out.append([(v-mean)/den*p[name+".gain"][j]+p[name+".bias"][j] for j,v in enumerate(row)])
        return out
    def linear(x,name):
        w,b=p[name+".w"],p[name+".b"]
        return [[math.fsum(v*w[j*len(b)+k] for j,v in enumerate(row))+b[k] for k in range(len(b))] for row in x]
    def add(a,b): return [[u+v for u,v in zip(r,s)] for r,s in zip(a,b)]
    a=norm(x,"ln1"); q,k,v=[linear(a,n) for n in ("q","k","v")]
    att=[]
    for i,row in enumerate(q):
        z=[]
        for h in range(2):
            scores=[math.fsum(row[h*2+t]*key[h*2+t] for t in range(2))/math.sqrt(2) for key in k[:i+1]]
            e=[math.exp(s-max(scores)) for s in scores]; den=math.fsum(e)
            z.extend(math.fsum(e[j]*v[j][h*2+t] for j in range(i+1))/den for t in range(2))
        att.append(z)
    r=add(x,linear(att,"o")); ff=linear(norm(r,"ln2"),"fc1")
    ff=[[v/(1+math.exp(-1.702*v)) for v in row] for row in ff]
    y=norm(add(r,linear(ff,"fc2")),"final")
    return [v for row in x for v in row],[v for row in y for v in row]

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("text_encoder.nex").resolve()
    data,p=fixture(); emb,a=reference(p,[256,257]); _,b=reference(p,[256,98])
    assert a[:4]==b[:4] and max(abs(x-y) for x,y in zip(a[4:],b[4:]))>1e-6
    want=emb+a+b
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"text-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS causal text conditioning"
            got=list(map(float,lines[:-1]))
            assert len(got)==24 and got[:8]==emb and got[8:12]==got[16:20],(mode,got)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,got,want)
            for n in range(1,6):
                r=run(n)
                assert r.returncode==1 and not r.stdout and ("assert" in r.stderr or "weights: invalid or unsupported safetensors" in r.stderr),(mode,n,r.stderr)
    print("PASS text encoder: 20 checkpoint tensors, 24 independent activations, causal isolation, five refusals")
if __name__=="__main__": main()
