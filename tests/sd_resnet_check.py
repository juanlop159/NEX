"""Independent F16 original-layout residual block and large header tests."""
import math,pathlib,struct,subprocess,sys,tempfile,json
from weights_check import ent
def fixture():
    specs=[("time_embedding.linear_1.weight",(6,4)),("time_embedding.linear_1.bias",(6,)),("time_embedding.linear_2.weight",(6,6)),("time_embedding.linear_2.bias",(6,))]
    for name,d in (("norm1",4),("norm2",6)):
        specs.extend((("res."+name+".weight",(d,)),("res."+name+".bias",(d,))))
    for name,ci,co,k in (("conv1",4,6,3),("conv2",6,6,3),("conv_shortcut",4,6,1)):
        specs.extend((("res."+name+".weight",(co,ci,k,k)),("res."+name+".bias",(co,))))
    specs.extend((("res.time_emb_proj.weight",(6,6)),("res.time_emb_proj.bias",(6,))))
    header={}; payload=bytearray(); p={}
    for i,(name,shape) in enumerate(specs):
        v=[1+((j+i)%5-2)/16 if "norm" in name and name.endswith("weight") else ((i*11+j*7)%31-15)/32 for j in range(math.prod(shape))]
        start=len(payload); payload.extend(struct.pack("<"+"e"*len(v),*v))
        header[name]=ent("F16",list(shape),start,len(payload)); p[name]=v
    raw=json.dumps(header,separators=(",",":")).encode()
    raw=raw+b" "*(70000-len(raw)); assert len(raw)==70000
    good=struct.pack("<Q",len(raw))+raw+payload
    bad=struct.pack("<Q",262145)+raw+payload
    return good,bad,p
def reference(p,t):
    def silu(v): return v/(1+math.exp(-v))
    def lin(x,n):
        w,b=p[n+".weight"],p[n+".bias"]; di=len(x)
        return [math.fsum(v*w[i*di+j] for j,v in enumerate(x))+b[i] for i in range(len(b))]
    ts=[math.cos(t*math.exp(-math.log(10000)*i/2)) for i in range(2)]+[math.sin(t*math.exp(-math.log(10000)*i/2)) for i in range(2)]
    temb=lin([silu(v) for v in lin(ts,"time_embedding.linear_1")],"time_embedding.linear_2")
    x=[(i*7%17-8)/8 for i in range(24)]
    def norm(a,n,c):
        out=[0]*len(a); width=c//2
        for g in range(2):
            ids=[i*c+j for i in range(6) for j in range(g*width,(g+1)*width)]
            mean=math.fsum(a[i] for i in ids)/len(ids); den=math.sqrt(math.fsum((a[i]-mean)**2 for i in ids)/len(ids)+1e-5)
            for i in ids: out[i]=silu((a[i]-mean)/den*p[n+".weight"][i%c]+p[n+".bias"][i%c])
        return out
    def conv(a,n,ci,co,k):
        w,b=p[n+".weight"],p[n+".bias"]; out=[]
        for y in range(2):
            for x0 in range(3):
                for o in range(co):
                    terms=[]
                    for i in range(ci):
                        for dy in range(k):
                            for dx in range(k):
                                yy,xx=y+dy-k//2,x0+dx-k//2
                                if 0<=yy<2 and 0<=xx<3: terms.append(a[(yy*3+xx)*ci+i]*w[((o*ci+i)*k+dy)*k+dx])
                    out.append(b[o]+math.fsum(terms))
        return out
    y=conv(norm(x,"res.norm1",4),"res.conv1",4,6,3); time=lin([silu(v) for v in temb],"res.time_emb_proj")
    y=[v+time[i%6] for i,v in enumerate(y)]
    y=conv(norm(y,"res.norm2",6),"res.conv2",6,6,3)
    return temb,[a+b for a,b in zip(y,conv(x,"res.conv_shortcut",4,6,1))]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_resnet.nex").resolve(); data,bad,p=fixture()
    t,a=reference(p,21); _,b=reference(p,777); want=t+a+b
    assert sum(abs(x-y) for x,y in zip(a,b))>1e-6
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-resnet.safetensors").write_bytes(data)
        (pathlib.Path(tmp)/"sd-resnet-bad.safetensors").write_bytes(bad)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD residual block"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==78
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(mode,got,want)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and ("assert" in r.stderr or "weights: invalid or unsupported safetensors" in r.stderr),(mode,n,r.stderr)
    print("PASS SD residual: 78 independent values, time contrast, chunk parity, large header and four refusals")
if __name__=="__main__": main()
