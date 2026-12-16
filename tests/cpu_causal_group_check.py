"""Compare shared causal panels with rectangular and per-head controls."""
import argparse, math, os, statistics, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def census(shape,budget):
    n,valid,d,dv,tile,heads=shape
    cap=min(1048576//valid,1048576//d,1048576//dv,50000000//(valid*(d+dv)))
    used=pairs=0
    for row in range(0,n,tile):
        for start in range(row,min(n,row+tile),cap):
            end=min(row+tile,n,start+cap);width=min(valid,end)
            if width<valid and used+width*(d+dv)<=budget:used+=width*(d+dv)
            else:width=valid
            pairs+=(end-start)*width
    return used,pairs

def oracle(shape):
    n,valid,d,dv,tile,heads=shape
    k=[((i*17)%37-18)/19 for i in range(n*d)]
    v=[((i*11)%23-11)/13 for i in range(n*dv)]
    out=[]
    for head in range(heads):
        q=[(((i+head*7)*13)%31-15)/7 for i in range(n*d)]
        for row in range(n):
            end=min(valid,row+1)
            score=[math.fsum(q[row*d+t]*k[j*d+t] for t in range(d))/math.sqrt(d) for j in range(end)]
            peak=max(score);p=[math.exp(x-peak) for x in score];den=math.fsum(p)
            out.extend(math.fsum(p[j]/den*v[j*dv+c] for j in range(end)) for c in range(dv))
    return out

def call(exe,route,shape,mode,budget,ok=True):
    start=time.monotonic()
    proc=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_causal_group_check.nex'),*map(str,(mode,*shape,budget))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=120)
    elapsed=time.monotonic()-start
    if not ok:assert proc.returncode!=0;return None
    assert proc.returncode==0,proc.stderr
    lines=proc.stdout.decode().splitlines()
    assert len(lines)==4 and lines[0]=='NEX-CPU-CAUSAL-GROUP/1' and lines[-1]=='END NEX-CPU-CAUSAL-GROUP/1'
    got=[float(x) for x in lines[2][1:-1].split()]
    assert len(got)==shape[0]*shape[3]*shape[-1] and all(math.isfinite(x) for x in got)
    return got,int(lines[1]),elapsed

def delta(a,b):return max(abs(x-y) for x,y in zip(a,b))

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--representative',action='store_true');a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=0.;parity=0.
        for shape in ((1,1,3,2,1,1),(5,3,4,3,2,4),(9,9,7,5,4,4),(35,33,4,3,8,2)):
            want=oracle(shape);ref,_,_=call(exe,route,shape,2,0)
            for mode,budget in ((3,0),(4,0),(4,1),(4,64),(4,1048576),(5,1048576)):
                got,used,_=call(exe,route,shape,mode,budget)
                assert used==(census(shape,budget)[0] if mode==4 else 0)
                err=delta(got,want);diff=delta(got,ref);assert err<=1e-10 and diff<=1e-10
                count+=len(got);worst=max(worst,err);parity=max(parity,diff)
        for budget in (-1,1048577,1.5):call(exe,route,(5,3,4,3,2,4),4,budget,False)
        print(route,'PASS',count,'components; oracle error',worst,'rectangular delta',parity,flush=True)
        if route=='run' and a.representative:
            for shape in ((512,256,128,128,32,4),(512,512,128,128,32,4)):
                ref,_,t0=call(exe,route,shape,2,1048576)
                got,used,t1=call(exe,route,shape,5,1048576)
                assert delta(ref,got)<=1e-10 and used==census(shape,1048576)[0]
                pairs=census(shape,1048576)[1];print('representative',shape,'payload elements',used,'pairs',pairs,'seconds',t0,t1,'delta',delta(ref,got),flush=True)
if __name__=='__main__':main()
