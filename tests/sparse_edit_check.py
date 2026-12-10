"""Independent basis expansion for sparse coefficient insert/overwrite/delete."""
import pathlib
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from multiscale_check import basis

def expected():
    b=basis(); coeff={0:F(1,2),1:F(1,4),2:F(-1,8),3:F(3,8)}
    out=[]
    for patch in ({0:0,4:F(1,8),63:F(-1,4)},{4:0,20:F(1,8),63:F(1,2)},{63:0}):
        coeff.update(patch)
        y=[F(0)]*64
        for i,value in coeff.items():
            for j,sign in b[i][0]: y[j]+=sign*value
        out.extend(y)
    return list(map(float,out))

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sparse_edit.nex").resolve()
    want=expected(); assert len(want)==192
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS immutable sparse coefficient edits"
            assert list(map(float,lines[:-1]))==want,(mode,len(lines),len(want))
            for n in range(1,6):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS sparse edits: 192 exact outputs, support locality, prior state unchanged, five refusals")
if __name__=="__main__": main()
