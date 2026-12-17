"""Native causal GEMM: independent oracle, future/padding perturbations, timings."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]

def oracle(n,valid,d,dv,variant):
    scale=128 if variant==1 else 1
    q=[scale*((i*13)%31-15)/7 for i in range(n*d)]
    k=[scale*((i*17)%37-18)/19 for i in range(n*d)]
    v=[((i*11)%23-11)/13 for i in range(n*dv)]
    if variant==2:
        k[valid*d:]=[1000000]*((n-valid)*d);v[valid*dv:]=[1000000]*((n-valid)*dv)
    if variant==3:
        for i in range((valid-1)*d,valid*d):k[i]+=10
        for i in range((valid-1)*dv,valid*dv):v[i]+=10
    out=[]
    for r in range(n):
        end=min(valid,r+1)
        scores=[math.fsum(q[r*d+t]*k[j*d+t] for t in range(d))/math.sqrt(d) for j in range(end)]
        peak=max(scores);p=[math.exp(x-peak) for x in scores];den=math.fsum(p)
        out.extend(math.fsum(p[j]/den*v[j*dv+i] for j in range(end)) for i in range(dv))
    return out

def run(exe,route,shape,tile,variant,mode):
    start=time.perf_counter()
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_causal_check.nex'),*map(str,(mode,*shape,tile,variant))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=90)
    elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines()
    assert len(lines)==3 and lines[0]=='NEX-CPU-CAUSAL/1' and lines[-1]=='END NEX-CPU-CAUSAL/1'
    values=[float(x) for x in lines[1][1:-1].split()]
    assert len(values)==shape[0]*shape[3] and all(math.isfinite(x) for x in values)
    return values,elapsed

def error(a,b):return max((abs(x-y) for x,y in zip(a,b)),default=0.)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=0.;delta=0.
        for shape in ((1,1,3,2),(5,3,4,3),(7,7,5,4),(9,1,8,5),(35,33,4,3)):
            n,valid,d,dv=shape
            for tile in sorted({1,min(4,n),n}):
                reference={}
                for variant in (0,1,2,3):
                    want=oracle(*shape,variant)
                    outputs={}
                    for mode in (0,2):
                        got,_=run(exe,route,shape,tile,variant,mode)
                        e=error(got,want);assert e<=1e-10,(route,shape,tile,variant,mode,e)
                        worst=max(worst,e);count+=len(got);outputs[mode]=got
                        if variant==0:reference[mode]=got
                        if variant==2:assert got==reference[mode],('padding leak',shape,tile,mode)
                        if variant==3:
                            cut=(valid-1)*dv
                            assert got[:cut]==reference[mode][:cut],('future leak',shape,tile,mode)
                            assert error(got[cut:],reference[mode][cut:])>1e-6
                    e=error(outputs[0],outputs[2]);assert e<=1e-10;delta=max(delta,e)
        print(route,'PASS',count,'components; oracle max error',worst,'backend delta',delta,flush=True)
        if a.benchmark and route=='run':
            for shape,tile in (((64,32,32,32),16),((64,64,32,32),16)):
                want=oracle(*shape,0);times={0:[],2:[]}
                for mode in (0,2,2,0,0,2):
                    got,elapsed=run(exe,route,shape,tile,0,mode);assert error(got,want)<=1e-10;times[mode].append(elapsed)
                print('benchmark',shape,'seconds',times,'median ratio',statistics.median(times[0])/statistics.median(times[2]),flush=True)
if __name__=='__main__':main()
