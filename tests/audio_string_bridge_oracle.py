"""Independent dense stiffness/mass reference for a string plus one resonant body."""
import math
from audio_string_oracle import plan,source,pickup,integers,H
def trace(job):
    p=plan(job["string"]);n,dx,m,t,l2,gamma=p
    spec=job["body"];integers(spec,3);mass,freq,damp=spec
    assert 100<=mass<=10000000 and 20000<=freq<=8000000 and 0<=damp<=100000
    mass*=1e-6; kb=mass*(math.tau*freq*.001)**2;damp*=.001
    assert H**2*kb/mass<=3.24
    bridge=job["bridge"];integers(bridge,2);pos,k=bridge
    i,w=pickup(n,pos,True);assert 0<=k<=1000000
    assert 4*l2+2*H**2*k*max(w,1-w)/m<=3.24 and H**2*(kb+2*k)/mass<=3.24
    body=job["body_nm"];assert type(body) is int and abs(body)<=10000000
    count=job["steps"];assert type(count) is int and 1<=count<=1024 and count*n<=65536
    masses=[m]*(n-1)+[mass]; damping=[gamma]*(n-1)+[damp]
    stiffness=[[0.]*n for _ in range(n)]
    for j in range(n-1):
        stiffness[j][j]=2*t/dx
        if j+1<n-1:stiffness[j][j+1]=stiffness[j+1][j]=-t/dx
    stiffness[-1][-1]=kb
    g=[0.]*n;g[i-1]=1-w;g[i]=w;g[-1]=-1
    for j in range(n):
        for a in range(n):stiffness[j][a]+=k*g[j]*g[a]
    def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
    def apply(a):return [dot(r,a) for r in stiffness]
    def energy(a,b):return math.fsum(mm*(y-x)**2 for mm,x,y in zip(masses,a,b))/(2*H**2)+dot(a,apply(b))/2
    q=source(p,job["source"])[1:-1]+[body*1e-9]
    prev=[x-H**2*y/(2*mm) for x,y,mm in zip(q,apply(q),masses)]
    initial=energy(prev,q);assert 0<=initial<=.05
    out=[initial];loss=0.
    for _ in range(count):
        force=-k*dot(g,q);assert abs(force)<=100
        acc=[-x/mm for x,mm in zip(apply(q),masses)]
        next_=[(2*y-(1-H*d/2)*x+H**2*a)/(1+H*d/2) for x,y,a,d in zip(prev,q,acc,damping)]
        v=[(z-x)/(2*H) for z,x in zip(next_,prev)]
        dissip=H*math.fsum(mm*d*u*u for mm,d,u in zip(masses,damping,v))
        loss+=dissip;e=energy(q,next_)
        assert abs(e-initial+loss)<=max(initial,loss,1e-25)*1e-8
        out.extend([0.]+next_[:-1]+[0.,next_[-1],force,e,dissip])
        prev,q=q,next_
    return out
