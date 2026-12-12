"""Rational inverse-map/alpha oracle for the camera plane fixture."""
from fractions import Fraction as F
import math,pathlib,subprocess,sys,tempfile

def expected():
    bg=[(i*11+20)%256 for i in range(18)]
    rgba=[(i*37+9)%256 for i in range(24)]
    rgba[3::4]=[0,255,128,255,0,255]
    out=[]
    for f in range(5):
        t=F(f,4); u=t*t*(3-2*t); zoom=1+u
        for layer in (1,2):
            cx=1+F(3,2)*u*layer; cy=F(1,2)-F(1,2)*u*layer
            for y in range(2):
                for x in range(3):
                    sx=1+(x-cx)/zoom; sy=F(1,2)+(y-cy)/zoom
                    # Gather from every source pixel, not the implementation's four taps.
                    weights=[max(0,1-abs(sx-i%3))*max(0,1-abs(sy-i//3))*F(rgba[4*i+3],255) for i in range(6)]
                    for c in range(3):
                        out.append(float(sum(weights[i]*rgba[4*i+c] for i in range(6))+(1-sum(weights))*bg[(y*3+x)*3+c]))
    return out
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("camera_plane.nex").resolve()
    want=expected(); assert len(want)==180
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS camera planes"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
            for n in (1,2,3,4,5,6):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS camera planes: 180 rational RGB values and six refusals")
if __name__=="__main__": main()
