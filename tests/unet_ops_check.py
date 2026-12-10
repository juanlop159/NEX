"""Independent group statistics and sinusoidal embedding oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile

def expected():
    x=[((i*7)%19-9)/8 for i in range(24)]
    out=[]
    for groups in (1,2,4):
        width=4//groups; y=[0]*24
        for g in range(groups):
            idx=[i*4+c for c in range(g*width,(g+1)*width) for i in range(6)]
            mean=math.fsum(x[i] for i in idx)/len(idx)
            var=math.fsum((x[i]-mean)**2 for i in idx)/len(idx)
            for i in idx:
                c=i%4; y[i]=(x[i]-mean)/math.sqrt(var+1e-6)*(1+c/8)+(c-2)/16
        out.extend(y)
    for t in (0,17,999):
        angles=[t*10000**(-i/63) for i in range(64)]
        out.extend([math.sin(a) for a in angles]+[math.cos(a) for a in angles])
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("unet_ops.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS U-Net normalisation and time embedding"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,max(abs(a-b) for a,b in zip(got,want)))
            for n in range(1,5):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS U-Net operators: 456 independent values, 4 refusals")
if __name__=="__main__": main()
