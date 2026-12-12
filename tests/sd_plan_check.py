"""Independent graph ledger for original SD widths; no model files."""
import pathlib,subprocess,sys,tempfile
from decimal import Decimal
def reference(n,nk=77,conv_limit=2_000_000_000):
    widths=[320,640,1280,1280]; td=1280; cd=768; b=128; qb=32
    ledger=[]; skip=[]; ops=[]
    def linear(r,i,o): ops.append((r,i,o,1))
    def conv(r,i,o): ops.append((r,i,o,9))
    def att(r,k,c): ops.append((r,c,k,0))
    def res(r,i,o):
        conv(r,i,o); linear(1,td,o); conv(r,o,o)
        if i!=o: linear(r,i,o)
    def spatial(r,c):
        for _ in range(5): linear(r,c,c)
        att(r,r,c); linear(r,c,c); linear(nk,cd,c); linear(nk,cd,c)
        att(r,nk,c); linear(r,c,c)
        if r*c*8*c>2_000_000_000: ops.append((0,0,0,-1))
        cap=1048576//(8*c)
        for start in range(0,r,cap):
            count=min(cap,r-start); linear(count,c,8*c); linear(count,4*c,c)
        linear(r,c,c)
    def mark(out):
        mac=weights=viol=count=0; peak=out
        viol+=out>1048576
        for r,i,o,k in ops:
            if k==-1: viol+=1; continue
            count+=1
            if k==0:
                work=2*r*i*o; sizes=(r*i,o*i); cap=min(qb,50_000_000//(2*o*i))
            else:
                work=r*i*o*k; weights+=i*o*k; sizes=(r*i,r*o)
                cap=min(b,1048576//(i*k))
                if k==9: cap=min(cap,200_000_000//(r*i*k))
            peak=max(peak,*sizes); viol+=sum(v>1048576 for v in sizes)+(work>(conv_limit if k==9 else 2_000_000_000))+(cap<1)
            mac+=work
        ledger.extend([len(ledger)//8+1,out,sum(r*c for r,c in skip),mac,weights,peak,viol,count])
        ops.clear()
    linear(1,320,td); linear(1,td,td); mark(td)
    r=n*n; c=320; conv(r,4,c); skip.append((r,c)); mark(r*c)
    for level,o in enumerate(widths):
        for _ in range(2):
            res(r,c,o); c=o
            if level<3: spatial(r,c)
            skip.append((r,c)); mark(r*c)
        if level<3:
            conv(r,c,c); r//=4; skip.append((r,c)); mark(r*c)
    res(r,c,c); mark(r*c); spatial(r,c); mark(r*c); res(r,c,c); mark(r*c)
    for level,o in enumerate(reversed(widths)):
        for _ in range(3):
            rr,sc=skip.pop(); assert rr==r
            res(r,c+sc,o); c=o
            if level>0: spatial(r,c)
            mark(r*c)
        if level<3: r*=4; conv(r,c,c); mark(r*c)
    conv(r,c,4); mark(r*4)
    assert not skip and len(ledger)==256
    summary=[int(n<=16),sum(ledger[3::8]),sum(ledger[4::8]),max(ledger[5::8]),max(ledger[2::8]),sum(ledger[6::8]),sum(ledger[7::8])]
    return summary+ledger
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_plan.nex").resolve()
    want=[v for n in (8,16,32,64) for v in reference(n)]
    assert reference(8)[5]==0 and reference(64)[5]>0
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD resource ledger"
            got=[int(Decimal(v)) for v in lines[:-1]]
            assert got==want,(mode,[(i,x,y) for i,(x,y) in enumerate(zip(got,want)) if x!=y][:20])
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD ledger: 1052 exact values, 128 stage records, three refusals")
if __name__=="__main__": main()
