"""Independent SD-style block oracle; no learned weights."""
import math,pathlib,struct,subprocess,sys,tempfile
from weights_check import checkpoint,ent
def fixture():
    specs=[]
    for n in ("norm1","norm2","norm3"):
        specs.extend(((n+".weight",(4,)),(n+".bias",(4,))))
    for a,cd in (("attn1",4),("attn2",5)):
        specs.extend(((a+".to_q.weight",(4,4)),(a+".to_k.weight",(4,cd)),(a+".to_v.weight",(4,cd)),(a+".to_out.0.weight",(4,4)),(a+".to_out.0.bias",(4,))))
    specs.extend((("ff.net.0.proj.weight",(10,4)),("ff.net.0.proj.bias",(10,)),("ff.net.2.weight",(4,5)),("ff.net.2.bias",(4,))))
    header={}; payload=bytearray(); p={}
    for i,(name,shape) in enumerate(specs):
        v=[1+((j+i)%5-2)/16 if name.startswith("norm") and name.endswith("weight") else ((i*11+j*7)%31-15)/32 for j in range(math.prod(shape))]
        start=len(payload); payload.extend(struct.pack("<"+"e"*len(v),*v))
        header["block."+name]=ent("F16",list(shape),start,len(payload)); p[name]=v
    return checkpoint(header,payload),p
def reference(p,change):
    x=[[(i*7%13-6)/8 for i in range(r*4,r*4+4)] for r in range(3)]
    ctx=[[(i*3%11-5)/8 for i in range(r*5,r*5+5)] for r in range(2)]
    if change: ctx[0][4]+=1
    def norm(a,n):
        out=[]
        for row in a:
            mean=math.fsum(row)/4; den=math.sqrt(math.fsum((v-mean)**2 for v in row)/4+1e-5)
            out.append([(v-mean)/den*p[n+".weight"][j]+p[n+".bias"][j] for j,v in enumerate(row)])
        return out
    def linear(a,n):
        di=len(a[0]); w=p[n+".weight"]; do=len(w)//di; b=p.get(n+".bias",[0]*do)
        return [[math.fsum(v*w[k*di+j] for j,v in enumerate(row))+b[k] for k in range(do)] for row in a]
    def add(a,b): return [[u+v for u,v in zip(r,s)] for r,s in zip(a,b)]
    def att(a,ctx,n):
        q,k,v=linear(a,n+".to_q"),linear(ctx,n+".to_k"),linear(ctx,n+".to_v")
        out=[]
        for row in q:
            z=[]
            for h in range(2):
                scores=[math.fsum(row[h*2+j]*key[h*2+j] for j in range(2))/math.sqrt(2) for key in k]
                e=[math.exp(s-max(scores)) for s in scores]; den=math.fsum(e)
                z.extend(math.fsum(e[i]*v[i][h*2+j] for i in range(len(k)))/den for j in range(2))
            out.append(z)
        return linear(out,n+".to_out.0")
    a=norm(x,"norm1"); y=add(x,att(a,a,"attn1")); z=add(y,att(norm(y,"norm2"),ctx,"attn2"))
    ff=linear(norm(z,"norm3"),"ff.net.0.proj")
    gate=[[r[j]*r[j+5]*.5*math.erfc(-r[j+5]/math.sqrt(2)) for j in range(5)] for r in ff]
    return [v for row in add(z,linear(gate,"ff.net.2")) for v in row]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_transformer.nex").resolve(); data,p=fixture()
    a,b=reference(p,False),reference(p,True); assert sum(abs(x-y) for x,y in zip(a,b))>1e-6
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-transformer.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD transformer block"
            got=list(map(float,lines[:-1])); assert len(got)==24
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,a+b)),(mode,got,a+b)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and ("assert" in r.stderr or "weights: invalid or unsupported safetensors" in r.stderr),(mode,n,r.stderr)
    print("PASS SD transformer: 24 independent values, context contrast, chunk parity, four refusals")
if __name__=="__main__": main()
