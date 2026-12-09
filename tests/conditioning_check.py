"""Independent adaptive-normalisation and rectangular cross-attention oracle."""
import math
import pathlib
import subprocess
import sys

def reference():
    x=[[.25,-.5],[1.,.75]]
    ctx=[[(i-4)/5 for i in range(r*3,r*3+3)] for r in range(3)]
    sizes=[4,2,6,2,6,2,4,2]
    p=[[((i*5+j*3)%13-6)/8 for j in range(n)] for i,n in enumerate(sizes)]
    shift=[.125,-.25]; scale=[.5,-.125]; gate=[.75,-.5]
    def linear(rows,w,b):
        return [[math.fsum(v*w[j*2+k] for j,v in enumerate(row))+b[k] for k in range(2)] for row in rows]
    normalized=[]
    for row in x:
        mean=math.fsum(row)/2
        den=math.sqrt(math.fsum((v-mean)**2 for v in row)/2+1e-5)
        normalized.append([(v-mean)/den*(1+scale[j])+shift[j] for j,v in enumerate(row)])
    q=linear(normalized,p[0],p[1]); k=linear(ctx,p[2],p[3]); v=linear(ctx,p[4],p[5])
    att=[]
    for query in q:
        s=[math.fsum(a*b for a,b in zip(query,key))/math.sqrt(2) for key in k]
        e=[math.exp(z-max(s)) for z in s]
        att.append([math.fsum(w*val[j] for w,val in zip(e,v))/math.fsum(e) for j in range(2)])
    result=linear(att,p[6],p[7])
    return [a+gate[j]*b for row,r in zip(x,result) for j,(a,b) in enumerate(zip(row,r))]

def main(command=None):
    variants = [('native', command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ('run','interpret')]
    src=pathlib.Path(__file__).with_name("conditioning.nex").resolve()
    want=reference()
    for mode, prefix in variants:
        r=subprocess.run(prefix+[str(src)],capture_output=True,text=True,timeout=60)
        assert r.returncode==0,(mode,r.stdout,r.stderr)
        lines=r.stdout.splitlines()
        assert lines[-1]=="PASS conditioned transformer primitives",(mode,lines)
        got=list(map(float,lines[:-1]))
        assert len(got)==len(want) and all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,got,want)
    print("PASS adaptive conditioning and cross attention against independent reference")

if __name__=="__main__":
    main()
