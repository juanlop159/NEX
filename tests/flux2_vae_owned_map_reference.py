"""Deterministic host-side bitwise reproduction of the residual/map transformations.

This is algorithmic evidence, not an execution of NEX or a runtime benchmark.
"""
import math
import random
import struct


def bits(x):
    return struct.pack(">d",x)


def run():
    rng=random.Random(61427)
    count=0
    additions=0
    cases=128
    for _ in range(cases):
        h,w,c=rng.randint(1,20),rng.randint(1,20),rng.randint(1,64)
        groups=rng.choice([i for i in range(1,c+1) if c%i==0])
        tile=rng.randint(1,100)
        width=c//groups
        x=[rng.uniform(-5,5) for _ in range(h*w*c)]
        gain=[rng.uniform(.5,1.5) for _ in range(c)]
        bias=[rng.uniform(-1,1) for _ in range(c)]
        tiles=[x[i:i+tile*c] for i in range(0,len(x),tile*c)]

        def norm(mapped):
            mean=[0.]*groups
            var=[0.]*groups
            out=[]
            mapping=[i//width for i in range(c)]
            def route(a):
                ch=0
                for j,z in enumerate(a):
                    if not mapped:ch=j%c
                    yield z,ch,mapping[ch] if mapped else ch//width
                    if mapped:
                        ch+=1
                        ch=0 if ch==c else ch
            for a in tiles:
                for z,ch,k in route(a):mean[k]+=z
            mean=[z/(h*w*width) for z in mean]
            for a in tiles:
                for z,ch,k in route(a):
                    d=z-mean[k]
                    var[k]+=d*d
            var=[math.sqrt(z/(h*w*width)+1e-6) for z in var]
            for a in tiles:
                for z,ch,k in route(a):
                    t=(z-mean[k])/var[k]*gain[ch]+bias[ch]
                    out.append(t/(1+math.exp(-t)) if t>=0 else t*math.exp(t)/(1+math.exp(t)))
            return mean+var+out
        a,b=norm(False),norm(True)
        assert all(bits(i)==bits(j) for i,j in zip(a,b))
        count+=len(a)
        left=x
        right=[rng.uniform(-10,10) for _ in left]
        ref=[a+b for a,b in zip(left,right)]
        l,r=left[:],right[:]
        for i in range(len(l)):
            l[i]=l[i]+right[i]
            r[i]=left[i]+r[i]
        assert all(bits(a)==bits(b)==bits(c) for a,b,c in zip(ref,l,r))
        additions+=2*len(ref)
    print(dict(cases=cases,norm_fields=count,residual_fields=additions,total=count+additions))
    assert (count,additions)==(414612,822032)
    n=4*32*32
    vals=[n*512]*3
    for i,c in enumerate((512,512,256,128)):
        vals += [n*c]*3
        if i<3:n*=4
    assert len(vals)==15 and sum(vals)==188743680 and max(vals)==33554432
    print(dict(residual_calls=len(vals),residual_elements=sum(vals),cumulative_MiB=sum(vals)*8/1048576,max_MiB=max(vals)*8/1048576))

if __name__=="__main__":
    if not __debug__:raise SystemExit("assertions required")
    run()
