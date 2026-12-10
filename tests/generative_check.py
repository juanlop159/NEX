"""Independent end-to-end DiT-like velocity/Heun reference, artificial weights."""
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

def specs(context_dim=3):
    s=[("in.w",(4,6)),("in.b",(6,)),("time.w",(6,18)),("time.b",(18,))]
    for prefix,cd in (("self",6),("cross",context_dim)):
        for name,di in (("q",6),("k",cd),("v",cd),("o",6)):
            s.extend(((prefix+"."+name+"w",(di,6)),(prefix+"."+name+"b",(6,))))
    s.extend((("ff.gw",(6,3)),("ff.gb",(3,)),("ff.uw",(6,3)),("ff.ub",(3,)),
              ("ff.dw",(3,6)),("ff.db",(6,)),("out.w",(6,4)),("out.b",(4,))))
    s.extend((("decoder.gain",(2,)),("decoder.bias",(2,)),("decoder.conv",(3,2,1,1,2)),
              ("decoder.cb",(3,)),("decoder.proj",(3,12)),("decoder.pb",(12,))))
    return s

def fixture(wrong=False,context_dim=3):
    header={}; payload=bytearray(); params={}
    for i,(name,shape) in enumerate(specs(context_dim)):
        n=math.prod(shape); values=[((i*11+j*7)%19-9)/64 for j in range(n)]
        start=len(payload); payload.extend(struct.pack("<"+"e"*n,*values))
        if wrong and name=="in.w": shape=(6,4)
        header[name]=ent("F16",shape,start,len(payload)); params[name]=values
    return checkpoint(header,payload),params

def reference(p,context=None,unconditional=None,adaptive=None):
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
    ctx=[[(i-2)/4 for i in range(j,j+3)] for j in (0,3)] if context is None else context
    empty=[[0.,0.,0.]] if unconditional is None else unconditional
    def guided(x,t):
        u=velocity(x,t,empty); c=velocity(x,t,ctx)
        return [2*b-a for a,b in zip(u,c)]
    x=[((i*7)%19-9)/8 for i in range(16)]
    if adaptive is not None:
        # Independent time controller using Fraction rather than integer ticks.
        from fractions import Fraction as F
        atol,rtol,level,max_level,budget=adaptive
        t=F(0); dt=F(1,2**level); minimum=F(1,2**max_level)
        trace=[]; accepted=rejected=evaluations=0; v=None
        while t<1:
            nxt=t+dt; assert nxt<=1
            if v is None: v=guided(x,float(t)); evaluations+=1
            e=[a+float(dt)*b for a,b in zip(x,v)]
            v1=guided(e,float(nxt)); evaluations+=1
            assert evaluations<=budget
            h=[a+float(dt)*(b+c)/2 for a,b,c in zip(x,v,v1)]
            err=max(abs(b-c)/(atol+rtol*max(abs(a),abs(c))) for a,b,c in zip(x,e,h))
            ok=err<=1; trace.extend([float(t),float(nxt),err,int(ok)])
            if ok:
                x=h; t=nxt; accepted+=1; v=None
                if err<=.25 and t%(2*dt)==0 and t+2*dt<=1: dt*=2
            else:
                rejected+=1; assert dt>minimum; dt/=2
        return x,trace,[accepted,rejected,evaluations]
    for i in range(3):
        t=i/3; nxt=(i+1)/3; dt=nxt-t
        v=guided(x,t); e=[a+dt*b for a,b in zip(x,v)]
        v1=guided(e,nxt); x=[a+dt*(b+c)/2 for a,b,c in zip(x,v,v1)]
    return x

def rgb_reference(x,p):
    # Independently decode with frame-local statistics and previous/current taps.
    a=[]
    for t in range(2):
        f=x[t*8:t*8+8]; mean=math.fsum(f)/8
        den=math.sqrt(math.fsum((v-mean)**2 for v in f)/8+1e-5)
        a.extend((v-mean)/den*p["decoder.gain"][j%2]+p["decoder.bias"][j%2] for j,v in enumerate(f))
    frames=[]
    for t in range(2):
        pixels=[0]*48
        for xx in range(4):
            hidden=[]
            for c in range(3):
                terms=[]
                for st in range(max(0,t-1),t+1):
                    for j in range(2):
                        terms.append(a[(st*4+xx)*2+j]*p["decoder.conv"][(c*2+st-t+1)*2+j])
                z=math.fsum(terms)+p["decoder.cb"][c]
                hidden.append(z/(1+math.exp(-z)))
            for dy in range(2):
                for dx in range(2):
                    for ch in range(3):
                        j=(dy*2+dx)*3+ch
                        v=math.fsum(hidden[k]*p["decoder.proj"][k*12+j] for k in range(3))+p["decoder.pb"][j]
                        pixels[(dy*8+2*xx+dx)*3+ch]=math.floor(127.5*(1+max(-1,min(1,v)))+.5)
        frames.append(bytes(pixels))
    return frames

def main(command=None):
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("generative.nex").resolve()
    from nexvm_native import png_pixels
    data,p=fixture(); want=reference(p); frames=rgb_reference(want,p)
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"generative-fixture.safetensors"
        for mode,prefix in variants:
            path.write_bytes(data)
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS conditioned flow pipeline",(mode,lines)
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
            for frame in range(2):
                w,h,pixels=png_pixels((pathlib.Path(tmp)/f"flow-frame{frame}.png").read_bytes())
                assert (w,h,pixels)==(8,2,frames[frame]),(mode,frame,w,h,pixels,frames[frame])
            for n in (1,2,3):
                bad=run(n); assert bad.returncode==1 and "assert" in bad.stderr.lower(),(mode,n,bad.stderr)
            path.write_bytes(fixture(True)[0])
            bad=run(0); assert bad.returncode==1 and "weights: invalid or unsupported safetensors" in bad.stderr,(mode,bad.stderr)
    print("PASS checkpoint-to-latent flow pipeline: 16 latent activations, 96 RGB channels, exact shape and 3 scheduler refusals")

if __name__=="__main__":
    main()
