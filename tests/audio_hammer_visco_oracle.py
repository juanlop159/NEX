"""Independent dissipative hammer oracle with full-state midpoint solves."""
from audio_network_check import model,ints,H

def gradient(k,d0,d1):
    lo,hi=sorted((d0,d1))
    if hi<=0: return 0.
    if lo==hi: return k*hi**2
    start=max(0.,lo)
    return k*(hi-start)/(hi-lo)*(start**2+4*((start+hi)/2)**2+hi**2)/6

def model_visco(job):
    n,s,energy,step=model(job)
    spec=job["hammer"]; ints(spec,4)
    node,mass,k,gap=spec
    assert 0<=node<n and 100<=mass<=100000 and 1000000<=k<=10000000000 and 0<=gap<=1000000
    raw=job["hammer_initial"]; ints(raw,2)
    assert abs(raw[0])<=1000000 and abs(raw[1])<=5000000
    c=job["contact_damping_micro_Ns_m"]
    assert type(c) is int and 0<=c<=100000000
    mass*=1e-6; gap*=1e-9; c*=1e-6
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
        def end(f):
            return d_free-f*(response[node]+H**2/(2*mass))
        def law(d1):
            return max(0.,gradient(k,d0,d1)+c*(max(0.,d1)-max(0.,d0))/H)
        lo,hi=0.,law(d_free)
        for _ in range(60):
            mid=(lo+hi)/2
            if mid<law(end(mid)): lo=mid
            else: hi=mid
        f=(lo+hi)/2
        assert 0<=f<=10000
        t,loss=step(s,[f*x for x in unit])
        b=[a[0]+H*a[1]-H**2*f/(2*mass),a[1]-H*f/mass]
        d1=b[0]-t[node]-gap
        contact=(law(d1)-gradient(k,d0,d1))*(d1-d0)
        assert contact>=0
        return t,b,f,loss,contact
    return n,s,a,total,advance

def trace_visco(job,count):
    n,s,a,total,advance=model_visco(job)
    initial=total(s,a); network=contact=impulse=peak=0.; active=0; out=[]
    for _ in range(count):
        t,b,f,loss,heat=advance(s,a)
        network+=loss; contact+=heat; impulse+=f*H; peak=max(peak,f); active+=f>0
        e=total(t,b)
        assert loss>=0 and heat>=0
        assert abs(e-initial+network+contact)<=max(initial,1e-30)*1e-9
        out.extend(t+b+[f,e,loss,heat]); s,a=t,b
    return out,[initial,total(s,a),network,contact,peak,impulse,active,a[1]]
