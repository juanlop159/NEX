"""Independent reference for masked attention and groupwise packed Q4 GEMM."""
import math
import pathlib
import subprocess
import sys

def expected():
    q=[(i-2)*.75 for i in range(6)]
    k=[((i*7)%11-5)*.5 for i in range(10)]
    v=[((i*3)%13-6)/3 for i in range(15)]
    a=[]
    for row,(lo,hi) in enumerate(((0,5),(1,4),(3,3))):
        if lo==hi:
            a.extend([0.]*3)
            continue
        scores=[math.fsum(q[row*2+t]*k[j*2+t] for t in range(2))/math.sqrt(2) for j in range(lo,hi)]
        e=[math.exp(z-max(scores)) for z in scores]
        a.extend(math.fsum(p*v[j*3+c] for p,j in zip(e,range(lo,hi)))/math.fsum(e) for c in range(3))
    di,dout,g=29,3,13
    w=[((i*13)%31-15)/7 if i%dout!=2 else 0. for i in range(di*dout)]
    deq=[0.]*len(w)
    for col in range(dout):
        for start in range(0,di,g):
            inds=[i*dout+col for i in range(start,min(start+g,di))]
            s=max(abs(w[i]) for i in inds)/7
            for i in inds:
                deq[i]=s*max(-7,min(7,math.floor(w[i]/s+.5))) if s else 0.
    x=[((i*11)%19-9)/5 for i in range(2*di)]
    a.extend(math.fsum(x[r*di+i]*deq[i*dout+j] for i in range(di))
             for r in range(2) for j in range(dout))
    return a

def main(command=None):
    variants = [('native', command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ('run','interpret')]
    source=pathlib.Path(__file__).with_name("memory_compute.nex").resolve()
    want=expected()
    for mode, prefix in variants:
        r=subprocess.run(prefix+[str(source),"0"],capture_output=True,text=True,timeout=60)
        assert r.returncode==0,(mode,r.stdout,r.stderr)
        lines=r.stdout.splitlines()
        assert lines[-1]=="PASS memory compute",(mode,lines)
        got=list(map(float,lines[:-1]))
        assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,got,want)
        for n in range(1,7):
            bad=subprocess.run(prefix+[str(source),str(n)],capture_output=True,text=True,timeout=60)
            assert bad.returncode==1 and "assert" in bad.stderr.lower(),(mode,n,bad.returncode,bad.stdout,bad.stderr)
        for n in range(7,11):
            bad=subprocess.run(prefix+[str(source),str(n)],capture_output=True,text=True,timeout=60)
            assert bad.returncode==1 and "Q4: nonzero group requires a normal scale" in bad.stderr,(mode,n,bad.stdout,bad.stderr)
    print("PASS online attention and Q4 GEMM against independent oracle; 10 refusals on all selected paths")

if __name__=="__main__":
    main()
