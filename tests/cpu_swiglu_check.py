"""Independent SwiGLU oracle and shared activation benchmark."""
import argparse, math, os, statistics, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def oracle(shape,exact):
    n,d,h,_,_,_=shape;da,db=(8,16) if exact else (7,19)
    x=[((i*13)%31-15)/da for i in range(n*d)]
    g=[((i*17)%37-18)/db for i in range(h*d)]
    u=[((i*11)%23-11)/db for i in range(h*d)]
    out=[]
    for r in range(n):
        for j in range(h):
            a=math.fsum(x[r*d+k]*g[j*d+k] for k in range(d));b=math.fsum(x[r*d+k]*u[j*d+k] for k in range(d))
            z=a/(1+math.exp(-a)) if a>=0 else a*math.exp(a)/(1+math.exp(a))
            out.append(z*b)
    return out
def call(exe,route,shape,mode,exact):
    start=time.perf_counter();p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_swiglu_check.nex'),*map(str,(mode,*shape,exact))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=90);elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines();assert len(lines)==4 and lines[0]=='NEX-CPU-SWIGLU/1' and lines[-1]=='END NEX-CPU-SWIGLU/1'
    got=[float(x) for x in lines[2][1:-1].split()];assert len(got)==shape[0]*shape[2] and all(math.isfinite(x) for x in got)
    return int(lines[1]),got,elapsed
def error(a,b):return max(abs(x-y) for x,y in zip(a,b))
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--benchmark',action='store_true');a=p.parse_args();exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=delta=0.
        for shape in ((1,3,5,1,3,2),(5,9,11,2,4,3),(7,17,13,3,5,4)):
            for exact in (0,1):
                want=oracle(shape,exact);ref=None
                for mode in (0,1,2):
                    selected,got,_=call(exe,route,shape,mode,exact);assert selected==(1 if mode==1 else 0)
                    err=error(want,got);assert err<=1e-10;worst=max(worst,err);count+=len(got)
                    if ref is None:ref=got
                    else:delta=max(delta,error(ref,got));assert error(ref,got)<=1e-10
        print(route,'PASS',count,'components; max oracle error',worst,'backend delta',delta,flush=True)
        if route=='run':
            shape=(17,768,257,16,64,32);ref=call(exe,route,shape,0,1);got=call(exe,route,shape,2,1);assert got[0]==1 and got[1]==ref[1];print('positive policy PASS',shape,len(got[1]),flush=True)
            if a.benchmark:
                for shape in ((33,768,512,32,128,64),(32,2560,256,32,64,32),(32,3072,256,32,64,32)):
                    times={0:[],2:[]};ref=None
                    for mode in (0,2,2,0,0,2):
                        selected,got,elapsed=call(exe,route,shape,mode,1);assert selected==(1 if mode==2 else 0)
                        if ref is None:ref=got
                        else:assert got==ref
                        times[mode].append(elapsed)
                    print('benchmark',shape,'seconds',times,'ratio',statistics.median(times[0])/statistics.median(times[2]),flush=True)
if __name__=='__main__':main()
