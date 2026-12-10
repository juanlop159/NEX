"""Independent exact rational Dirichlet system, not iterative CG."""
from fractions import Fraction as F
import math,pathlib,subprocess,sys,tempfile
def case(f):
    h,w=5,6; x=[v for i in range(h*w) for v in (i%w*3+i//w*5,100-2*i)]
    hole=[i for i in range(h*w) if (f==1 and 0<i//w<h-1 and 0<i%w<w-1) or (f==2 and (i%w<2 or i in (15,16))) or f==3 or (f==4 and i!=0)]
    if not hole or len(hole)==h*w: return x,hole
    ids={p:i for i,p in enumerate(hole)}; m=len(hole); mat=[[F(0) for _ in range(m+2)] for _ in hole]
    for i,p in enumerate(hole):
        for q in range(h*w):
            if abs(p//w-q//w)+abs(p%w-q%w)!=1: continue
            mat[i][i]+=1
            if q in ids: mat[i][ids[q]]-=1
            else:
                for ch in range(2): mat[i][m+ch]+=x[2*q+ch]
    for i in range(m):
        pivot=mat[i][i]; assert pivot
        mat[i]=[v/pivot for v in mat[i]]
        for j in range(m):
            if j!=i:
                q=mat[j][i]; mat[j]=[a-q*b for a,b in zip(mat[j],mat[i])]
    for i,p in enumerate(hole):
        for ch in range(2): x[2*p+ch]=float(mat[i][m+ch])
    return x,hole
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("harmonic_fill.nex").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS sparse harmonic fill"
            values=list(map(float,lines[:-1])); assert len(values)==320
            for f in range(5):
                status,holes,steps,residual=values[f*64:f*64+4]; got=values[f*64+4:f*64+64]; want,mask=case(f)
                assert status==(0 if f==3 else 1) and holes==len(mask) and 0<=steps<=128 and residual<=1e-9
                for i,(a,b) in enumerate(zip(got,want)):
                    if i//2 not in mask or f==3: assert a==b,(mode,f,i,a,b)
                    else: assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-9),(mode,f,i,a,b)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS harmonic fill: 300 outputs, exact rational oracle, capped solver and four refusals")
if __name__=="__main__": main()
