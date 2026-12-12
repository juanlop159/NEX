"""Independent seeded noise and exact nearest-neighbour preview oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile
from nexvm_native import png_pixels
def reference():
    seed=17; values=[]
    for _ in range(4608):
        seed=seed*16807%2147483647; u=seed/2147483647
        seed=seed*16807%2147483647; v=seed/2147483647
        r=math.sqrt(-2*math.log(u)); t=2*math.pi*v
        values.extend((r*math.cos(t),r*math.sin(t)))
    return [v for i,v in enumerate(values) if i%3072<8 or i%3072>=3064]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("creator_noise.nex").resolve()
    expected=reference(); assert len(expected)==48
    want=bytes(((y//3*32+x//3)*3+c)*37%256 for y in range(96) for x in range(96) for c in range(3))
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=d,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS creator deterministic noise and preview"
            got=list(map(float,lines[:-1])); assert len(got)==len(expected)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,expected))
            assert png_pixels((d/"preview.png").read_bytes())==(96,96,want)
            (d/"preview.png").unlink()
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=d,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr and not (d/"preview.png").exists(),(mode,n,r.stderr)
    print("PASS creator noise: 48 independent values, 27,648 exact RGB bytes and four refusals")
if __name__=="__main__": main()
