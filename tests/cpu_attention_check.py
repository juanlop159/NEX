"""Native dense attention, independent stable-softmax oracle and wall timings."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]

def oracle(nq,nk,d,dv,wide):
    scale=256 if wide else 1
    q=[scale*((i*13)%31-15)/7 for i in range(nq*d)]
    k=[scale*((i*17)%37-18)/19 for i in range(nk*d)]
    v=[((i*11)%23-11)/13 for i in range(nk*dv)]
    out=[]
    for r in range(nq):
        scores=[math.fsum(q[r*d+t]*k[j*d+t] for t in range(d))/math.sqrt(d) for j in range(nk)]
        peak=max(scores);p=[math.exp(x-peak) for x in scores];den=math.fsum(p)
        out.extend(math.fsum(p[j]/den*v[j*dv+i] for j in range(nk)) for i in range(dv))
    return out

def run(exe,route,shape,tile,wide,mode):
    start=time.perf_counter()
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_attention_check.nex'),*map(str,(mode,*shape,tile,wide))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=90)
    elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines()
    assert len(lines)==3 and lines[0]=='NEX-CPU-ATTENTION/1' and lines[-1]=='END NEX-CPU-ATTENTION/1'
    values=[float(x) for x in lines[1][1:-1].split()]
    assert len(values)==shape[0]*shape[3] and all(math.isfinite(x) for x in values)
    return values,elapsed

def error(a,b):return max(abs(x-y) for x,y in zip(a,b))

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--representative',action='store_true',help='additional 512-key, head-width 128 benchmark on run');a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=0.;delta=0.
        for shape in ((1,1,3,2),(3,5,7,4),(9,17,8,11),(5,33,16,3)):
            for wide in (0,1):
                want=oracle(*shape,wide)
                for tile in sorted({1,shape[0],max(1,shape[0]//2)}):
                    ref,_=run(exe,route,shape,tile,wide,0);got,_=run(exe,route,shape,tile,wide,2)
                    worst=max(worst,error(ref,want),error(got,want));delta=max(delta,error(ref,got))
                    assert error(ref,want)<=1e-10 and error(got,want)<=1e-10 and error(ref,got)<=1e-10,(shape,wide,tile,worst,delta)
                    count+=2*len(got)
        print(route,'PASS',count,'components; oracle max error',worst,'backend max difference',delta,flush=True)
        if route=='run':
            shapes=[((24,128,32,32),12)]
            if a.representative:shapes.append(((16,512,128,128),8))
            for shape,tile in shapes:
                want=oracle(*shape,0);times={0:[],2:[]};outputs={};worst=0.
                for mode in (0,2,2,0,0,2):
                    got,elapsed=run(exe,route,shape,tile,0,mode)
                    e=error(got,want);assert e<=1e-10;worst=max(worst,e)
                    times[mode].append(elapsed);outputs[mode]=got
                delta=error(outputs[0],outputs[2]);assert delta<=1e-10
                print('run attention',shape,'wall seconds',times,'median ratio',statistics.median(times[0])/statistics.median(times[2]),'max oracle error',worst,'backend delta',delta,flush=True)
if __name__=='__main__':main()
