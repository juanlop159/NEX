"""Independent direct block-basis Haar coefficients and exact SSE oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F

H,W,C,L=4,8,2,2
def basis():
    # Map packed indices to direct signed pixel support, not a separable transform.
    result={}
    for level in (1,2):
        size=2**level; hh=H//size; ww=W//size
        for band_y,band_x in ((0,1),(1,0),(1,1)) if level<L else ((0,0),(0,1),(1,0),(1,1)):
            for y in range(hh):
                for x in range(ww):
                    for c in range(C):
                        i=((y+band_y*hh)*W+x+band_x*ww)*C+c
                        terms=[]
                        for dy in range(size):
                            for dx in range(size):
                                sign=(-1 if band_y and dy>=size//2 else 1)*(-1 if band_x and dx>=size//2 else 1)
                                terms.append((((y*size+dy)*W+x*size+dx)*C+c,sign))
                        result[i]=(terms,not(band_y or band_x))
    assert len(result)==64
    return result

def expected():
    b=basis(); out=[]
    for f in range(2):
        x=[F((i*7)%23-11,16) if f==0 else F(i%2,4)+F((i//2+i//16)%2,2) for i in range(64)]
        coeff=[sum((x[k]*sign for k,sign in b[i][0]),F(0))/len(b[i][0]) for i in range(64)]
        out.extend(coeff)
        coarse=[i for i in b if b[i][1]]
        details=sorted((i for i in b if not b[i][1]),key=lambda i:(-len(b[i][0])*coeff[i]**2,i))
        last=None
        for budget in (0,1,7,12,60):
            keep=set(coarse+details[:budget]); y=[F(0)]*64
            for i in keep:
                for k,sign in b[i][0]: y[k]+=sign*coeff[i]
            error=sum((a-z)**2 for a,z in zip(x,y))
            omitted=sum(len(b[i][0])*coeff[i]**2 for i in b if i not in keep)
            assert error==omitted and (last is None or error<=last)
            last=error
            for i in range(64): out.extend((int(i in keep),y[i]))
            out.append(error)
        assert last==0 and x==y
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("multiscale.nex").resolve()
    want=expected(); assert len(want)==1418
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS orthogonal multiscale selection"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS multiscale: 1418 exact rational values, optimal SSE under equal coefficient cost, six refusals")
if __name__=="__main__": main()
