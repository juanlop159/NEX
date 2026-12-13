"""Dense finite-dimensional reference for a fractional string contact."""
import math
from audio_string_oracle import plan,source,pickup,energy,H

def contact_model(job,pos):
    p=plan(job["string"]);n,dx,m,t,l2,gamma=p
    i,w=pickup(n,pos,True);weights=[0.]*(n-1);weights[i-1]=1-w;weights[i]=w
    stiffness=[[0.]*(n-1) for _ in range(n-1)]
    for j in range(n-1):
        stiffness[j][j]=2*t/dx
        if j+1<n-1:stiffness[j][j+1]=stiffness[j+1][j]=-t/dx
    def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
    def sample(q):return dot(weights,q[1:-1])
    def apply(q):return [dot(row,q[1:-1]) for row in stiffness]
    q=source(p,job["source"]);a=[0.]+[x-H**2*k/(2*m) for x,k in zip(q[1:-1],apply(q))]+[0.]
    def advance(a,b,f):
        assert abs(f)<=100
        d=H*gamma/2
        return [0.]+[(2*y-(1-d)*x+H**2*(v*f-k)/m)/(1+d)
                     for x,y,v,k in zip(a[1:-1],b[1:-1],weights,apply(b))]+[0.]
    response=advance([0.]*(n+1),[0.]*(n+1),1.)
    def loss(a,c):return m*gamma/(4*H)*math.fsum((y-x)**2 for x,y in zip(a,c))
    return p,a,q,sample,advance,sample(response),loss

def potential(k,d):return k*max(0.,d)**3/3
def gradient(k,a,b):
    lo,hi=sorted((a,b))
    if hi<=0:return 0.
    if lo==hi:return k*hi**2
    start=max(lo,0.)
    return k*(hi-start)/(hi-lo)*(start**2+4*((start+hi)/2)**2+hi**2)/6
def bisect_force(law,free,compliance):
    lo,hi=0.,law(free)
    for _ in range(60):
        mid=(lo+hi)/2
        if mid<law(free-compliance*mid):lo=mid
        else:hi=mid
    return (lo+hi)/2
