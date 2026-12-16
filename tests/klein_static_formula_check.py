"""Independent dense flow control for static text projection; no NEX required."""
import math
import random
from modern_flow_oracle import flat,linear,rows,stack

def fixture(seed):
    rng=random.Random(seed)
    heads,hd,h,v,c,ni,nt=1,8,11,4,6,3,2
    d=heads*hd
    def w(n):return [rng.randint(-7,7)/64 for _ in range(n)]
    def gains():return [1+x for x in w(hd)]
    def dual():return [w(3*d*d),gains(),gains(),w(d*d),w(2*h*d),w(h*d)]
    def single():return [w(d*(3*d+2*h)),gains(),gains(),w(d*(d+h))]
    j=dict(cfg=[heads,hd,h,v,1e-6,2000],axes=[2]*4,
           ids=[0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,1,0,0],
           double=[[dual(),dual()]],single=[single()],lastw=w(d*v))
    text=rows(w(nt*c),c);image=w(ni*v);iw=w(v*d);tw=w(c*d)
    # A deterministic, deliberately time-sensitive modulation control.
    bases={name:w(size*d*d) for name,size in [('imod',6),('tmod',6),('smod',3),('lastmod',2)]}
    def condition(t):
        vec=[[math.sin((i+1)*t)+.25*math.cos((i+1)*t) for i in range(d)]]
        return {name:linear(vec,z,len(z)//d)[0] for name,z in bases.items()}
    def trajectory(steps,reuse,stale=False):
        x=image[:];projected=flat(linear(text,tw,d));frozen=projected[:];history=[]
        for i in range(steps):
            t=1-i/steps
            context=projected if reuse else flat(linear(text,tw,d))
            vel=stack(dict(j,img=flat(linear(rows(x,v),iw,d)),txt=context,**condition(1 if stale else t)))
            x=[a-b/steps for a,b in zip(x,vel)];history.append(x)
            assert projected==frozen
        return history
    for steps in (1,2,4):
        baseline=trajectory(steps,False);cached=trajectory(steps,True)
        assert cached==baseline
        if steps>1:assert trajectory(steps,True,True)[-1]!=baseline[-1]
    return 7*ni*v

def main():
    if not __debug__:raise SystemExit('assertions required')
    count=sum(fixture(seed) for seed in (17,73,1907,7419))
    assert count==336
    print('PASS independent dense static projection',count,'trajectory components; stale time modulation rejected')

if __name__=='__main__':main()
