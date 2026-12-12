"""Independent checkpoint-to-transformer numerical oracle, standard library only."""
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile

SPECS=[("n1",(4,)),("wq",(4,4)),("bq",(4,)),("wk",(4,4)),("bk",(4,)),
       ("wv",(4,4)),("bv",(4,)),("wo",(4,4)),("bo",(4,)),("n2",(4,)),
       ("wg",(4,3)),("bg",(3,)),("wu",(4,3)),("bu",(3,)),("wd",(3,4)),("bd",(4,))]
def fixture():
    header={}
    payload=bytearray()
    params={}
    for i,(name,shape) in enumerate(SPECS):
        n=math.prod(shape)
        values=[1+(j-1)/16 if name.startswith("n") else ((i*11+j*7)%17-8)/32 for j in range(n)]
        start=len(payload)
        payload.extend(struct.pack("<"+"e"*n,*values))
        header[name]={"shape":shape,"data_offsets":[start,len(payload)],"dtype":"F16"}
        params[name]=values
    raw=json.dumps(header,separators=(",",":")).encode()
    raw+=b" "*(-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw+payload,params

def reference(p):
    x=[[(i-3)/4 for i in range(4)],[(i-3)/4 for i in range(4,8)]]
    def norm(x,g):
        return [[v*g[j]/math.sqrt(math.fsum(z*z for z in row)/4+1e-5) for j,v in enumerate(row)] for row in x]
    def linear(x,w,b):
        return [[math.fsum(a*w[j*len(b)+i] for j,a in enumerate(row))+bi for i,bi in enumerate(b)] for row in x]
    def rope(x):
        return [[row[2*h]*math.cos(t)-row[2*h+1]*math.sin(t) if j==0
                 else row[2*h]*math.sin(t)+row[2*h+1]*math.cos(t)
                 for h in range(2) for j in range(2)] for t,row in enumerate(x)]
    a=norm(x,p["n1"])
    q,k=[rope(linear(a,p["w"+c],p["b"+c])) for c in ("q","k")]
    v=linear(a,p["wv"],p["bv"])
    att=[]
    for row in q:
        out=[]
        for h in range(2):
            scores=[sum(row[2*h+j]*key[2*h+j] for j in range(2))/math.sqrt(2) for key in k]
            e=[math.exp(s-max(scores)) for s in scores]
            out.extend(sum(e[t]*v[t][2*h+j] for t in range(2))/sum(e) for j in range(2))
        att.append(out)
    r=[[u+v for u,v in zip(a,b)] for a,b in zip(x,linear(att,p["wo"],p["bo"]))]
    n=norm(r,p["n2"])
    g=linear(n,p["wg"],p["bg"])
    u=linear(n,p["wu"],p["bu"])
    f=linear([[a/(1+math.exp(-a))*b for a,b in zip(ga,up)] for ga,up in zip(g,u)],p["wd"],p["bd"])
    return [a+b for row,ff in zip(r,f) for a,b in zip(row,ff)]

def main(command=None):
    variants = [('native', command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ('run','interpret')]
    source=pathlib.Path(__file__).with_name("transformer.nex").resolve()
    data,p=fixture()
    expected=reference(p)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"transformer-fixture.safetensors").write_bytes(data)
        for mode, prefix in variants:
            r=subprocess.run(prefix+[str(source)],cwd=tmp,capture_output=True,text=True,timeout=60)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            out=[float(x) for x in r.stdout.splitlines()]
            assert len(out)==len(expected),(mode,out)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(out,expected)),(mode,out,expected)
    print("PASS loaded F16 checkpoint transformer against independent reference (8 activations, all selected paths)")

if __name__=="__main__":
    main()
