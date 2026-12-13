"""Independent analytical sine-basis stiff-string trajectory reference."""
import math
from audio_string_oracle import plan,source,H
def trace(job):
    p=plan(job["string"]);n,dx,m,t,l2,gamma=p
    raw=job["rigidity_nano_Nm2"];assert type(raw) is int and 0<=raw<=100000000
    ei=raw*1e-9;mu=m/dx;beta=ei*H**2/(mu*dx**4)
    assert 4*l2+16*beta<=3.24
    mode=job["mode"];assert type(mode) is int and 1<=mode<n
    count=job["steps"];assert type(count) is int and 1<=count<=1024 and count*n<=65536
    wave=math.pi*mode/(n*dx);z=math.sin(math.pi*mode/(2*n))
    continuum=math.sqrt((t*wave**2+ei*wave**4)/mu)/math.tau
    lattice=math.asin(math.sqrt(l2*z*z+4*beta*z**4))/(math.pi*H)
    basis=[[math.sqrt(2/n)*math.sin(math.pi*k*j/n) for j in range(1,n)] for k in range(1,n)]
    eigen=[4*l2*math.sin(math.pi*k/(2*n))**2+16*beta*math.sin(math.pi*k/(2*n))**4 for k in range(1,n)]
    q=source(p,job["source"])
    b=[math.fsum(x*y for x,y in zip(row,q[1:-1])) for row in basis]
    a=[(1-l/2)*x for x,l in zip(b,eigen)]
    def energy(a,b):
        return m/(2*H**2)*math.fsum((y-x)**2+l*x*y for x,y,l in zip(a,b,eigen))
    def reconstruct(v):return [0.]+[math.fsum(basis[k][j]*v[k] for k in range(n-1)) for j in range(n-1)]+[0.]
    initial=energy(a,b);out=[continuum,lattice,initial];loss=0.;d=H*gamma/2
    for _ in range(count):
        next_=[((2-l)*y-(1-d)*x)/(1+d) for x,y,l in zip(a,b,eigen)]
        dissip=m*gamma/(4*H)*math.fsum((z-x)**2 for x,z in zip(a,next_))
        loss+=dissip;e=energy(b,next_)
        assert abs(e-initial+loss)<=max(initial,loss,1e-25)*1e-8
        out.extend(reconstruct(next_)+[e,dissip]);a,b=b,next_
    return out
