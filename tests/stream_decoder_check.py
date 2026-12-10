"""Independent causal streaming decoder oracle, including ring wrap/reset."""
import math
import pathlib
import subprocess
import sys
import tempfile

def reference():
    h,w,ci,hidden,groups,scale=2,3,4,3,2,2
    out=[]
    for kt in (1,3):
        p=[]
        for i,n in enumerate((4,4,hidden*kt*3*3*ci,3,36,12)):
            p.append([1+j/4 if i==0 else ((i*5+j*3)%17-8)/64 for j in range(n)])
        x=[((i*7)%29-14)/16 for i in range(7*h*w*ci)]
        a=[0.]*len(x)
        for t in range(7):
            for g in range(groups):
                idx=[(t*h*w+pos)*ci+c for pos in range(h*w) for c in range(g*2,g*2+2)]
                mean=math.fsum(x[i] for i in idx)/len(idx)
                sd=math.sqrt(math.fsum((x[i]-mean)**2 for i in idx)/len(idx)+1e-5)
                for i in idx: a[i]=(x[i]-mean)/sd*p[0][i%ci]+p[1][i%ci]
        rgb=[0.]*(7*h*w*12)
        for t in range(7):
            for y in range(h):
                for xx in range(w):
                    z=[]
                    for co in range(hidden):
                        terms=[]
                        for st in range(max(0,t-kt+1),t+1):
                            for sy in range(max(0,y-1),min(h,y+2)):
                                for sx in range(max(0,xx-1),min(w,xx+2)):
                                    for ch in range(ci):
                                        at=((st*h+sy)*w+sx)*ci+ch
                                        wi=(((co*kt+st-t+kt-1)*3+sy-y+1)*3+sx-xx+1)*ci+ch
                                        terms.append(a[at]*p[2][wi])
                        v=math.fsum(terms)+p[3][co]
                        z.append(v/(1+math.exp(-v)))
                    for dy in range(scale):
                        for dx in range(scale):
                            for ch in range(3):
                                j=(dy*scale+dx)*3+ch
                                rgb[((t*h*scale+y*scale+dy)*w*scale+xx*scale+dx)*3+ch]=math.fsum(z[k]*p[4][k*12+j] for k in range(hidden))+p[5][j]
        out.extend(rgb)
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("stream_decoder.nex").resolve()
    want=reference(); assert len(want)==1008
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS bounded causal stream"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,len(got))
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS bounded streaming decoder: 1008 independent outputs, exact batch parity, wrap/reset and six refusals")
if __name__=="__main__": main()
