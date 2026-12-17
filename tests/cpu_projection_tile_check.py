"""Native tiled projection: independent dot products and adaptive policy."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]

def run(exe,route,shape,mode,exact):
    start=time.monotonic()
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_projection_tile_check.nex'),*map(str,(mode,*shape,exact))],capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=90)
    elapsed=time.monotonic()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines()
    assert len(lines)==4 and lines[0]=='NEX-PROJECTION-TILE/1' and lines[-1]=='END NEX-PROJECTION-TILE/1'
    values=[float(x) for x in lines[2][1:-1].split()]
    assert len(values)==shape[0]*shape[2] and all(math.isfinite(x) for x in values)
    return int(lines[1]),values,elapsed

def oracle(shape,exact):
    n,di,co,_,_=shape;da,db=(8,16) if exact else (7,19)
    x=[((i*13)%31-15)/da for i in range(n*di)]
    w=[((i*17)%37-18)/db for i in range(co*di)]
    return [math.fsum(x[r*di+k]*w[o*di+k] for k in range(di)) for r in range(n) for o in range(co)]

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ('run','interpret')):
        count=0;worst=delta=0.
        for shape in ((1,3,7,1,2),(5,9,7,2,3),(7,17,13,3,5),(9,33,11,4,7)):
            for exact in (0,1):
                want=oracle(shape,exact)
                results=[run(exe,route,shape,mode,exact) for mode in (0,1,2)]
                assert [x[0] for x in results]==[0,1,0] and results[0][1]==results[2][1]
                for _,got,_ in results:
                    err=max(abs(x-y) for x,y in zip(got,want))
                    assert err<=(0 if exact else 1e-10);worst=max(worst,err);count+=len(want)
                delta=max(delta,max(abs(x-y) for x,y in zip(results[0][1],results[1][1])))
                assert delta<=1e-10
        print(route,'PASS',count,'component comparisons; oracle error',worst,'backend delta',delta,flush=True)
        if route=='run':
            # Validate the actual positive policy even in default CI.
            shape=(17,768,256,16,64)
            ref=run(exe,route,shape,0,1);got=run(exe,route,shape,2,1)
            assert got[0]==1 and got[1]==ref[1]
            if a.benchmark:
                for shape in ((97,768,256,32,64),(32,2560,256,32,64),(33,3072,256,32,64)):
                    times={0:[],2:[]};ref=None
                    for mode in (0,2,2,0,0,2):
                        selected,got,elapsed=run(exe,route,shape,mode,1)
                        assert selected==(1 if mode==2 else 0)
                        if ref is None:ref=got
                        else:assert got==ref
                        times[mode].append(elapsed)
                    print(shape,times,'median ratio',statistics.median(times[0])/statistics.median(times[2]),flush=True)
if __name__=='__main__':main()
