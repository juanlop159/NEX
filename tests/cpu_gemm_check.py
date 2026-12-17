"""Measure standard-runtime CPU GEMM, against independent dot products."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]

def check(exe,route,shape,exact,mode):
    m,k,n=shape;da,db=(8,16) if exact else (7,19)
    a=[((i*13)%31-15)/da for i in range(m*k)]
    b=[((i*17)%37-18)/db for i in range(k*n)]
    want=[math.fsum(a[i*k+t]*b[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]
    start=time.perf_counter()
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_gemm_check.nex'),*map(str,(mode,m,k,n,exact))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=90)
    elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines()
    assert len(lines)==3 and lines[0]=='NEX-CPU-GEMM/1' and lines[-1]=='END NEX-CPU-GEMM/1'
    got=[float(x) for x in lines[1][1:-1].split()]
    assert len(got)==len(want)
    error=max(abs(x-y) for x,y in zip(got,want))
    assert error<=(0 if exact else 1e-10),(shape,mode,error)
    return got,error,elapsed

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=0.
        for shape in ((1,9,7),(8,17,13),(4,257,5),(16,64,16)):
            for exact in (0,1):
                ref,e0,_=check(exe,route,shape,exact,0)
                got,e2,_=check(exe,route,shape,exact,2)
                assert max(abs(x-y) for x,y in zip(ref,got))<=(0 if exact else 1e-10)
                count+=2*len(got);worst=max(worst,e0,e2)
        print(route,'PASS',count,'components; max absolute error',worst,flush=True)
        if route=='run':
            times={0:[],2:[]}
            for mode in (0,2,2,0,0,2):
                _,_,elapsed=check(exe,route,(16,128,32),1,mode);times[mode].append(elapsed)
            print('run wall seconds',times,'median ratio',statistics.median(times[0])/statistics.median(times[2]),flush=True)
        for mode in (1,3):
            q=subprocess.run([str(exe),route,str(ROOT/'tools/creator_cpu_gemm_check.nex'),str(mode),'1','1','1','1'],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=10)
            assert q.returncode!=0
if __name__=='__main__':main()
