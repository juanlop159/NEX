"""Independent shape and candidate work ledger, no model files."""
import json,pathlib,subprocess,sys,tempfile
from decimal import Decimal
ROOT=pathlib.Path(__file__).resolve().parents[1]
def linear(rows,di,do,b):
    widths=[min(b,1048576//di,do-i) for i in range(0,do,min(b,1048576//di))]
    cap=max(widths); rc=min(rows,50000000//(di*cap))
    tiles=(rows+rc-1)//rc; copies=rows*di*len(widths)
    candidate=rows*di if rc<rows else 0
    ref_calls=sum((rows+min(rows,50000000//(di*c))-1)//min(rows,50000000//(di*c)) for c in widths)
    return [rows*di*do,len(widths),tiles,copies,candidate,copies-candidate,ref_calls,len(widths)*tiles]
def conv(h,w,ci,co,b,stride):
    rows=h*w//(stride*stride); k=1+9*ci; cap=min(co,b,1048576//k)
    rc=min(rows,50000000//(k*cap))
    blocks=(co+cap-1)//cap; tiles=(rows+rc-1)//rc
    valid=sum(1 for y in range(0,h,stride) for x in range(0,w,stride)
        for dy in (-1,0,1) for dx in (-1,0,1) if 0<=y+dy<h and 0<=x+dx<w)*ci
    useful=valid*co; padded=rows*k*co
    return [useful,padded,padded-useful,rows*k,valid,blocks,tiles,blocks*tiles]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    cases=[(0,77,768,320,128),(0,256,320,320,128),(0,77,768,3072,128),
           (0,256,1280,1280,256),(0,1,1,1,1),(0,17,7,19,3),
           (1,8,8,320,320,128,1),(1,16,16,320,320,128,1),
           (1,16,16,320,320,128,2),(1,1,1,4,5,3,1),
           (1,2,2,4,5,3,2),(1,8,6,4,4,3,1),(1,8,6,4,4,3,2)]
    with tempfile.TemporaryDirectory() as tmp:
        def run(a): return subprocess.run([str(exe),"run",str(ROOT/"tools/sd15_kernel_plan.nex"),*map(str,a)],cwd=tmp,capture_output=True,text=True,timeout=300)
        for a in cases:
            p=run(a); assert p.returncode==0,(a,p.stderr)
            expected=(linear if a[0]==0 else conv)(*a[1:])
            got=json.loads(p.stdout,parse_float=Decimal)
            assert got==dict(schema="nex-sd-kernel-ledger/1",route=a[0],values=expected),(a,got,expected)
        for a in ((2,1,1,1,1),(0,0,1,1,1),(0,1024,1024,4096,128),
                  (1,32,32,320,320,128,1),(1,8,5,4,4,3,2)):
            p=run(a); assert p.returncode==1 and not p.stdout and "assert" in p.stderr,(a,p.stderr)
        assert not list(pathlib.Path(tmp).iterdir())
    print("PASS SD kernel ledger: 13 independent cases, five refusals, no model I/O")
if __name__=="__main__": main()
