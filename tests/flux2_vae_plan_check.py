"""Independent enumeration of decoder operations, cache reuse and MAC totals."""
import argparse
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from klein_work_plan import vae_work

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,1,7,3,0),(2,3,4,11,2,0),(3,5,7,32,16,0),
       (4,4,16,32,32,1),(8,8,32,64,64,1),(16,16,32,128,128,1),
       (32,32,32,256,128,1))
# ph,pw,input tile,spatial tile,panel,profile

def geometry(mode):
    return [32,32,512,512,256,128,3] if mode else [3,2,8,8,6,4,2]

def oracle(ph,pw,itile,tile,panel,mode,allow):
    g=geometry(mode);z,groups,*rest=g
    stages=rest[:4];blocks=rest[4]
    a=[0]*16
    def conv(n,ci,co,k):
        di=ci*k*k
        block=min(panel,1048576//di)
        widths=[min(block,co-start) for start in range(0,co,block)]
        windows=[]
        for width in widths:
            cap=min(n,tile,1048576//di,50000000//(di*width))
            windows.append(tuple((start,min(cap,n-start)) for start in range(0,n,cap)))
        a[0]+=1;a[1]+=n*di*co;a[3]+=di*co
        a[4]+=sum(map(len,windows));a[6]+=sum(rows*di for ws in windows for _,rows in ws)
        reuse=allow and n*di<=262144 and windows.count(windows[0])>1
        if reuse:
            a[10]=max(a[10],n*di)
            a[7]+=n*di+sum(rows*di for ws in windows if ws!=windows[0] for _,rows in ws)
        else:
            # Independently partition equal-width full panels into banks.
            banks=[];bank=[];used=0
            for width,ws in zip(widths,windows):
                if width!=block or not allow:
                    if bank:banks.append(bank);bank=[];used=0
                    banks.append([(width,ws)]);continue
                if used+width*di>1048576:
                    banks.append(bank);bank=[];used=0
                bank.append((width,ws));used+=width*di
            if bank:banks.append(bank)
            for bank in banks:
                a[7]+=sum(rows*di for _,rows in bank[0][1])
                if len(bank)>1:
                    a[11]=max(a[11],sum(width*di for width,_ in bank))
    def residual(n,c):
        a[14]+=n*c;a[15]=max(a[15],n*c)
    def res(n,ci,co):
        residual(n,co)
        conv(n,ci,co,3);conv(n,co,co,3)
        if ci!=co:conv(n,ci,co,1)
    n=4*ph*pw;ci=stages[0]
    conv(n,z,z,1);conv(n,z,ci,3);res(n,ci,ci)
    for _ in range(4):conv(n,ci,ci,1)
    keys=[min(tile,n-i) for i in range(0,n,tile)]
    cap=min(tile,1048576//max(keys),50000000//(ci*max(keys)))
    queries=[min(cap,r-i) for r in keys for i in range(0,r,cap)]
    a[2]+=2*sum(queries)*sum(keys)*ci
    a[5]+=2*len(keys)*len(queries)
    a[8]+=len(queries)*sum(keys)*ci
    if allow and len(queries)>1 and n*ci<=262144:
        a[9]+=n*ci;a[10]=max(a[10],n*ci)
    else:a[9]+=a[8]
    residual(n,ci)
    res(n,ci,ci)
    for stage,co in enumerate(stages):
        for _ in range(blocks):res(n,ci,co);ci=co
        if stage<3:
            n*=4
            a[12]+=n*ci;a[13]=max(a[13],n*ci)
            conv(n,ci,ci,3)
    conv(n,ci,3,3)
    assert (a[1],a[2])==tuple(vae_work(g,ph,pw)[k] for k in ("convolution","attention"))
    return a

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("nex",type=Path,nargs="?")
    a=p.parse_args()
    if a.nex is None:
        for case in CASES:
            old=oracle(*case,0);new=oracle(*case,1)
            assert old[:7]==new[:7] and old[8]==new[8] and old[12:]==new[12:]
            assert new[7]<=old[7] and new[9]<=old[9] and new[10]<=262144 and new[11]<=1048576
            print(case,new)
        print("PASS independent planning reference only; no native execution");return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        def run(route,args):
            return subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_plan.nex"),*map(str,args)],
                                  cwd=tmp,capture_output=True,text=True,
                                  env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=120)
        for case in CASES:
            ph,pw,itile,tile,panel,mode=case
            for allow in (0,1):
                expected=oracle(*case,allow)
                for route in ("run","interpret"):
                    q=run(route,(ph,pw,itile,tile,panel,0,mode,allow))
                    assert q.returncode==0,q.stderr
                    lines=q.stdout.strip().splitlines()
                    assert len(lines)==3 and lines[0]=="NEX-FLUX2-PLAN/4" and lines[2]=="END NEX-FLUX2-PLAN/4"
                    fields=[Decimal(v) for v in lines[1][1:-1].replace(","," ").split()]
                    assert all(v.is_finite() and v==v.to_integral_value() for v in fields)
                    values=[int(v) for v in fields]
                    assert values==expected,(case,allow,route,values,expected)
            print(case,"PASS",flush=True)
        for route in ("run","interpret"):
            # Too many spatial tiles at the final resolution; reject without assets.
            q=run(route,(32,32,32,1,128,0,1,1))
            assert q.returncode!=0 and "NEX-FLUX2-PLAN/4" not in q.stdout
        assert not list(Path(tmp).iterdir())
    print("PASS native weight-free plan, independent MAC census and invalid geometry refusal")
if __name__=="__main__":main()
