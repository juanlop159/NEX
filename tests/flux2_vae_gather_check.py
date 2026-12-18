"""Independent virtual pixel and ordered narrow-dot checks. No external weights."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from flux2_vae_check import parse_rgb
from flux2_vae_narrow_check import direct

ROOT=Path(__file__).resolve().parents[1]
GATHER=ROOT/"tools/creator_flux2_gather_check.nex"
NARROW=ROOT/"tools/creator_flux2_narrow_check.nex"
ENV=dict(os.environ,NEX_NO_UPDATE="1",GOMAXPROCS="1")
TAG="NEX-FLUX2-GATHER/1"
# Physical geometry, input channels, kernel, scale, tile, first, count, list-backed.
SOURCE_CASES=(
    (1,1,32,3,2,1,0,4,0), (3,5,32,3,1,7,4,11,1),
    (3,5,32,3,2,7,9,23,0), (1,5,16,1,2,3,3,16,1),
    (5,1,17,3,2,2,1,19,0), (3,7,15,3,1,6,7,8,0),
    (2,3,16,3,2,1,0,1,1), (2,4,16,1,1,3,1,7,0),
)
REFUSALS=(
    (1,1,16,3,2,1,-1,2,0), (1,1,16,3,2,1,3,2,0),
    (1,1,16,3,2,1,0,0,0), (2,2,16,2,1,2,0,2,0),
    (1,1,16,3,2,1,0.5,2,0), (1,1,16,3,2,1,0,1.5,0),
    (8,8,512,3,2,64,0,228,0),
)

def oracle(case):
    ph,pw,c,k,scale,_,first,count,_=case
    # Explicit physical identities and repeated rows/columns, then zero padding.
    pixels=[[1+(y*pw+x)*c for x in range(pw) for _ in range(scale)]
            for y in range(ph) for _ in range(scale)]
    border=k//2
    zero=[0]*(pw*scale+2*border)
    padded=[zero]*border+[[0]*border+line+[0]*border for line in pixels]+[zero]*border
    values=[]
    for p in range(first,first+count):
        y,x=divmod(p,pw*scale)
        for row in padded[y:y+k]:
            for start in row[x:x+k]:
                values.extend(range(start,start+c) if start else [0]*c)
    assert len(values)==count*c*k*k
    return values

def cases():
    yield from SOURCE_CASES
    yield from ((5,9,512,3,2,11,12,13,0),(16,32,32,3,1,32,173,32,0),
                (3,512,16,3,1,127,511,514,0),(2,256,16,3,2,63,511,513,0),
                (1,2,128,3,2,1,3,5,1))
    rng=random.Random(917661)
    for _ in range(72):
        h,w=rng.randint(1,9),rng.randint(1,10)
        scale=rng.choice((1,2));n=h*w*scale*scale
        start=rng.randrange(n);count=rng.randint(1,min(37,n-start))
        yield h,w,rng.choice((1,7,15,16,17,32,64)),rng.choice((1,3)),scale,\
              rng.choice((1,3,5,7,11,19,64)),start,count,rng.randrange(2)

def call(exe,route,entry,params,tmp):
    return subprocess.run([str(exe),route,str(entry),*map(str,params)],
        cwd=tmp,env=ENV,capture_output=True,timeout=180)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    counts=dict(gather_calls=0,gather_values=0,refusals=0,narrow_calls=0,narrow_values=0)
    with tempfile.TemporaryDirectory() as tmp:
        bc=Path(tmp)/"gather.nxb";narrow=Path(tmp)/"narrow.nxb"
        for src,dst in ((GATHER,bc),(NARROW,narrow)):
            subprocess.run([str(exe),"build",str(src),"-o",str(dst)],cwd=tmp,env=ENV,
                           timeout=180,check=True,stdout=subprocess.DEVNULL)
        for route in ("exec","run","interpret"):
            entry=bc if route=="exec" else GATHER
            for case in (cases() if route=="exec" else SOURCE_CASES):
                q=call(exe,route,entry,(*case,0,0),tmp)
                got=parse_rgb(q,TAG);want=oracle(case)
                assert got==want,(route,case)
                counts["gather_calls"]+=1;counts["gather_values"]+=len(got)
            for case in REFUSALS:
                q=call(exe,route,entry,(*case,0,0),tmp)
                assert q.returncode!=0 and TAG.encode() not in q.stdout,(route,case,q.stderr)
                counts["refusals"]+=1
        for depth in (*range(1,14),30,63,287,288,289,290,291):
            for width in (1,2):
                m=5
                x=[((i*17)%53-26)/32 for i in range(m*depth)]
                w=[((i*13)%47-23)/64 for i in range(depth*width)]
                got=parse_rgb(call(exe,"exec",narrow,(m,depth,width,0),tmp),"NEX-FLUX2-NARROW/1")
                assert got==direct(x,w,m,depth,width),(depth,width)
                counts["narrow_calls"]+=1;counts["narrow_values"]+=len(got)
    print(json.dumps(counts,sort_keys=True))
    print("PASS explicit repeated grid, padding, split windows, list tiles and every depth remainder")

if __name__=="__main__":main()
