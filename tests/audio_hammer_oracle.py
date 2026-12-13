"""Independent nonlinear hammer oracle: full-state solves and quadrature."""
import math
from audio_network_check import model,ints,H

def hammer_model(job):
    n,s,energy,step=model(job)
    spec=job["hammer"]; ints(spec,4)
    node,mass,k,gap=spec
    assert 0<=node<n and 100<=mass<=100000 and 1000000<=k<=10000000000 and 0<=gap<=1000000
    raw=job["hammer_initial"]; ints(raw,2)
    assert abs(raw[0])<=1000000 and abs(raw[1])<=5000000
    mass*=1e-6; gap*=1e-9
    a=[raw[0]*1e-9,raw[1]*1e-6]
    unit=[float(i==node) for i in range(n)]
    response,_=step([0.]*(2*n),unit)
    def total(s,a):
        return energy(s)+mass*a[1]**2/2+k*max(0,a[0]-s[node]-gap)**3/3
    assert total(s,a)<=.05
    def advance(s,a):
        free,_=step(s)
        d0=a[0]-s[node]-gap
        d_free=a[0]+H*a[1]-free[node]-gap
        # Integrate k*d(t)^2 over the positive portion of the straight
        # penetration segment. Simpson quadrature is exact for a quadratic.
        def gradient(d1):
            lo,hi=sorted((d0,d1))
            if hi<=0: return 0.
            if lo==hi: return k*hi**2
            start=max(0.,lo)
            return k*(hi-start)/(hi-lo)*(start**2+4*((start+hi)/2)**2+hi**2)/6
        def end(f):
            return d_free-f*(response[node]+H**2/(2*mass))
        lo,hi=0.,gradient(d_free)
        for _ in range(60):
            mid=(lo+hi)/2
            if mid<gradient(end(mid)): lo=mid
            else: hi=mid
        f=(lo+hi)/2
        force=[f*x for x in unit]
        t,loss=step(s,force)
        b=[a[0]+H*a[1]-H**2*f/(2*mass),a[1]-H*f/mass]
        assert f>=0 and f<=10000
        return t,b,f,loss
    return n,s,a,total,advance

def trace(job,count):
    n,s,a,total,advance=hammer_model(job)
    initial=total(s,a); loss=0.; peak=0.; impulse=0.; active=0; out=[]
    for _ in range(count):
        t,b,f,d=advance(s,a)
        loss+=d; peak=max(peak,f); impulse+=f*H; active+=f>0
        e=total(t,b)
        assert d>=0 and abs(e-initial+loss)<=max(initial,1e-30)*1e-9
        out.extend(t+b+[f,e,d]); s,a=t,b
    return out,[initial,total(s,a),loss,peak,impulse,active,a[1]]
