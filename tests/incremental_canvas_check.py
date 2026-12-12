"""Independent signed basis support and dirty-tile reconstruction oracle."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from multiscale_check import basis

def expected():
    b=basis(); coeff={i:F(i+1,8) for i in range(4)}; out=[]
    for id,val in ((63,F(1,2)),(63,F(1,2)),(63,F(0)),(4,F(1,8)),(0,F(3,4))):
        changed=coeff.get(id,F(0))!=val
        coeff[id]=val
        dirty={((k//16)//3)*3+((k//2)%8)//3 for k,_ in b[id][0]} if changed else set()
        y=[F(0)]*64
        for j,v in coeff.items():
            for k,sign in b[j][0]: y[k]+=sign*v
        out.extend([int(changed),*(int(t in dirty) for t in range(6)),len(dirty)])
        for t in sorted(dirty):
            row,col=divmod(t,3); a,z=row*3,col*3
            tile=[y[(i*8+j)*2+c] for i in range(a,min(a+3,4)) for j in range(z,min(z+3,8)) for c in range(2)]
            out.extend([t,len(tile),*tile])
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("incremental_canvas.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS incremental sparse canvas"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,5):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS incremental canvas: {len(want)} exact values, five transitions, four refusals")
if __name__=="__main__": main()
