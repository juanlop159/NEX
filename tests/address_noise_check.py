"""Independent arbitrary precision Park-Miller jump and Gaussian spans."""
import math
import pathlib
import subprocess
import sys
import tempfile

M=2147483647
OFFSETS=(0,1,2,31,1000000,2147483644,2147483645,2147483646,123456789)
def state(seed,n):
    return seed*pow(16807,n,M)%M
def sample(seed,i):
    j=2*(i//2)
    u=state(seed,j+1)/M
    v=state(seed,j+2)/M
    r=math.sqrt(-2*math.log(u)); theta=6.283185307179586*v
    return r*(math.sin(theta) if i%2 else math.cos(theta))
def expected():
    out=[]
    for seed in (1,123,2026,M-1):
        out.extend(state(seed,n) for n in OFFSETS)
        out.extend(sample(seed,i) for i in range(90))
        out.extend(sample(seed,45+y*15+x*3+c) for y in (1,2) for x in (1,2,3) for c in range(3))
        out.extend(sample(seed,i) for i in range(M-4,M-1))
    return out
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("address_noise.nex").resolve()
    want=expected(); assert len(want)==480
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS addressable Gaussian noise"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            for i,(a,b) in enumerate(zip(got,want)):
                if i%120<9: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS addressable noise: 36 exact states, 444 Gaussian values, exact legacy parity, six refusals")
if __name__=="__main__": main()
