"""Independent motion-stencil oracle and exact RGB-gradient regression."""
import argparse
import json
import pathlib
import tempfile
from film_test_io import run

def stencils(f,w,h):
    stride=w*h*3
    for t in range(f-2):
        for p in range(stride):
            i=t*stride+p
            yield 0,((i,1),(i+stride,-2),(i+2*stride,1))
    for t in range(f-1):
        for y in range(h):
            for x in range(w):
                for c in range(3):
                    i=t*stride+(y*w+x)*3+c
                    for axis,offset,valid in ((1,3,x+1<w),(2,w*3,y+1<h)):
                        if valid:
                            yield axis,((i,1),(i+offset,-1),(i+stride,-1),(i+stride+offset,1))

def oracle(a,b,f,w,h,accel,mixed):
    groups=[[],[],[]]
    for k,s in stencils(f,w,h): groups[k].append(s)
    metrics=[0.0]*3
    grad=[0.0]*len(a)
    for k,group in enumerate(groups):
        weight=(accel,mixed,mixed)[k]
        for s in group:
            d=sum(v*(a[i]-b[i]) for i,v in s)
            metrics[k]+=d*d/len(group)
            for i,v in s: grad[i]+=2*weight*d*v/len(group)
    return metrics,grad

def near(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b): assert abs(x-y)<=1e-10*(1+abs(y)),(x,y)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=pathlib.Path)
    p.add_argument('--route',choices=('run','interpret'))
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for f,w,h in ((1,3,2),(2,1,1),(3,1,4),(4,3,2),(5,2,3)):
            n=f*w*h*3
            a=[((i*17+3)%31-15)/16 for i in range(n)]
            b=[((i*11+5)%23-11)/16 for i in range(n)]
            for aq,mq in ((0,0),(700,1250),(1000,0),(0,1000)):
                ac,mi=aq/1000,mq/1000
                m,g=oracle(a,b,f,w,h,ac,mi)
                def loss(x):
                    z,_=oracle(x,b,f,w,h,ac,mi)
                    return ac*z[0]+mi*(z[1]+z[2])
                for i in range(n):
                    x=a.copy(); x[i]+=1e-5
                    y=a.copy(); y[i]-=1e-5
                    assert abs((loss(x)-loss(y))/2e-5-g[i])<1e-8
                raws=[]
                for route in ((args.route,) if args.route else ('run','interpret')):
                    q=run(args.nex.resolve(strict=True),route,'creator_motion_stencil_check.nex',d,f,w,h,aq,mq)
                    assert q.returncode==0,q.stderr
                    result=json.loads(q.stdout); near(result['metrics'],m); near(result['grad'],g)
                    raws.append(q.stdout)
                if len(raws)==2: assert raws[0]==raws[1]
    print('PASS motion stencil: all RGB finite differences, boundaries and route parity')

if __name__=='__main__': main()
