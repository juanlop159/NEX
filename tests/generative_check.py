"""Independent end-to-end DiT-like velocity/Heun reference, artificial weights."""
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

def specs():
    s=[("in.w",(4,6)),("in.b",(6,)),("time.w",(6,18)),("time.b",(18,))]
    for prefix,cd in (("self",6),("cross",3)):
        for name,di in (("q",6),("k",cd),("v",cd),("o",6)):
            s.extend(((prefix+"."+name+"w",(di,6)),(prefix+"."+name+"b",(6,))))
    s.extend((("ff.gw",(6,3)),("ff.gb",(3,)),("ff.uw",(6,3)),("ff.ub",(3,)),
              ("ff.dw",(3,6)),("ff.db",(6,)),("out.w",(6,4)),("out.b",(4,))))
    return s

def fixture(wrong=False):
    header={}; payload=bytearray(); params={}
    for i,(name,shape) in enumerate(specs()):
        n=math.prod(shape); values=[((i*11+j*7)%19-9)/64 for j in range(n)]
        start=len(payload); payload.extend(struct.pack("<"+"e"*n,*values))
        if wrong and name=="in.w": shape=(6,4)
        header[name]=ent("F16",shape,start,len(payload)); params[name]=values
    return checkpoint(header,payload),params

def reference(p):
    def linear(x,w,b):
        return [[math.fsum(v*w[j*len(b)+k] for j,v in enumerate(row))+bk for k,bk in enumerate(b)] for row in x]
    def proj(x,name):
        return linear(x,p[name+"w"],p[name+"b"])
    def norm(x,shift=None,scale=None):
        out=[]
        for row in x:
            m=math.fsum(row)/len(row); den=math.sqrt(math.fsum((v-m)**2 for v in row)/len(row)+1e-5)
            out.append([(v-m)/den*(1+(scale[j] if scale else 0))+(shift[j] if shift else 0) for j,v in enumerate(row)])
        return out
    def add(a,b):
        return [[u+v for u,v in zip(x,y)] for x,y in zip(a,b)]
    def rope(x):
        result=[]
        for i,row in enumerate(x):
            out=[]
            for j,angle in enumerate((i//2,0,i%2)):
                a,b=row[2*j:2*j+2]
                out.extend((a*math.cos(angle)-b*math.sin(angle),a*math.sin(angle)+b*math.cos(angle)))
            result.append(out)
        return result
    def attention(q,k,v):
        out=[]
        for query in q:
            s=[math.fsum(a*b for a,b in zip(query,key))/math.sqrt(6) for key in k]
            ex=[math.exp(a-max(s)) for a in s]; den=math.fsum(ex)
            out.append([math.fsum(w*val[j] for w,val in zip(ex,v))/den for j in range(6)])
        return out
    def velocity(x,t,context):
        a=proj([x[i:i+4] for i in range(0,16,4)],"in.")
        time=[]
        for j in range(0,6,2):
            angle=t*10000**(-j/6); time.extend((math.sin(angle),math.cos(angle)))
        mod=proj([time],"time.")[0]
        n=norm(a); q=rope(proj(n,"self.q")); k=rope(proj(n,"self.k")); v=proj(n,"self.v")
        r=add(a,proj(attention(q,k,v),"self.o"))
        q=proj(norm(r,mod[:6],mod[6:12]),"cross.q")
        cross=proj(attention(q,proj(context,"cross.k"),proj(context,"cross.v")),"cross.o")
        r=add(r,[[v*mod[12+j] for j,v in enumerate(row)] for row in cross])
        n=norm(r); g=proj(n,"ff.g"); u=proj(n,"ff.u")
        ff=proj([[a/(1+math.exp(-a))*b for a,b in zip(gr,ur)] for gr,ur in zip(g,u)],"ff.d")
        return [v for row in proj(add(r,ff),"out.") for v in row]
    ctx=[[(i-2)/4 for i in range(j,j+3)] for j in (0,3)]
    def guided(x,t):
        u=velocity(x,t,[[0.,0.,0.]]); c=velocity(x,t,ctx)
        return [2*b-a for a,b in zip(u,c)]
    x=[((i*7)%19-9)/8 for i in range(16)]
    for i in range(3):
        t=i/3; nxt=(i+1)/3; dt=nxt-t
        v=guided(x,t); e=[a+dt*b for a,b in zip(x,v)]
        v1=guided(e,nxt); x=[a+dt*(b+c)/2 for a,b,c in zip(x,v,v1)]
    return x

def main(command=None):
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("generative.nex").resolve()
    data,p=fixture(); want=reference(p)
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"generative-fixture.safetensors"
        for mode,prefix in variants:
            path.write_bytes(data)
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS conditioned flow pipeline",(mode,lines)
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
            for n in (1,2,3):
                bad=run(n); assert bad.returncode==1 and "assert" in bad.stderr.lower(),(mode,n,bad.stderr)
            path.write_bytes(fixture(True)[0])
            bad=run(0); assert bad.returncode==1 and "weights: invalid or unsupported safetensors" in bad.stderr,(mode,bad.stderr)
    print("PASS checkpoint-to-latent flow pipeline: 16 activations, exact shape and 3 scheduler refusals")

if __name__=="__main__":
    main()
