"""Independent discrete sine basis oracle for the uniform string.

The spatial finite-difference stencil is diagonalized analytically.
The reference evolves the independent sine coordinates and reconstructs
the physical grid. No runtime dependencies beyond the Python stdlib.
"""
import math

H=1/48000

def integers(row,n):
    assert isinstance(row,list) and len(row)==n
    assert all(type(v) is int for v in row)

def plan(spec):
    integers(spec,5)
    length,density,tension,n,damping=spec
    assert 50000<=length<=10000000 and 10<=density<=1000000
    assert 100<=tension<=1000000 and 4<=n<=128 and 0<=damping<=100000
    dx=length*1e-6/n; mu=density*1e-6; tension*=.001
    l2=(H/dx)**2*tension/mu
    assert l2<=.81
    return n,dx,mu*dx,tension,l2,damping*.001

def source(p,row):
    integers(row,3)
    n,dx,m,t,l2,gamma=p; kind,k,amp=row
    if kind==2:
        assert k==amp==0
        return [0.]*(n+1)
    assert kind in (0,1) and 1<=k<n and abs(amp)<=10000000
    amp*=1e-9
    if kind==0: q=[amp*min(i/k,(n-i)/(n-k)) for i in range(n+1)]
    else: q=[amp*math.sin(math.pi*k*i/n) for i in range(n+1)]
    q[0]=q[-1]=0.
    return q

def energy(p,a,b):
    n,dx,m,t,l2,gamma=p
    return m/(2*H**2)*math.fsum((y-x)**2 for x,y in zip(a,b))+t/(2*dx)*math.fsum(
        (b[i+1]-b[i])*(a[i+1]-a[i]) for i in range(n))

def pickup(n,pos,interior=False):
    assert type(pos) is int and 0<=pos<=1000000
    x=pos*n/1000000; i=min(n-1,int(x)); w=x-i
    if interior: assert 1<=i and i+1<n
    return i,w

def pulses(p,count,rows):
    n=p[0]; assert type(count) is int and 2<=count<=96000
    assert isinstance(rows,list) and len(rows)<=32
    out=[]; bound=total=0
    for r in rows:
        integers(r,4); start,d,pos,impulse=r
        assert 0<=start and 2<=d<=4800 and start+d<=count and 0<abs(impulse)<=10000
        i,w=pickup(n,pos,True)
        shape=[math.sin(math.pi*(j+.5)/d) for j in range(d)]
        amplitude=impulse*1e-6/(H*math.fsum(shape))
        bound+=abs(amplitude); total+=d
        out.append((start,i,w,[amplitude*v for v in shape]))
    assert bound<=100 and total<=150000 and count*len(rows)<=3000000
    return out

def trace(job,forced=False):
    p=plan(job["string"]); n,dx,m,t,l2,gamma=p
    count=job["steps"]
    assert type(count) is int and 1<=count<=1024 and count*n<=65536
    q=source(p,job["source"])
    if forced: event=pulses(p,count,job["pulses"])
    else: event=[]
    # Orthonormal sine coordinates; eigenvalues of the second difference.
    basis=[[math.sqrt(2/n)*math.sin(math.pi*k*j/n) for j in range(1,n)] for k in range(1,n)]
    lam=[4*l2*math.sin(math.pi*k/(2*n))**2 for k in range(1,n)]
    def project(v): return [math.fsum(w*x for w,x in zip(row,v[1:-1])) for row in basis]
    def reconstruct(v): return [0.]+[math.fsum(basis[k][j]*v[k] for k in range(n-1)) for j in range(n-1)]+[0.]
    b=project(q); a=[(1-l/2)*x for x,l in zip(b,lam)]
    prev=reconstruct(a); current=reconstruct(b); initial=energy(p,prev,current)
    out=[initial]; total_work=total_loss=0.; impulses=[0.]*(n+1)
    for at in range(count):
        f=[0.]*(n+1)
        for start,i,w,shape in event:
            if 0<=at-start<len(shape):
                v=shape[at-start]; f[i]+=v*(1-w); f[i+1]+=v*w
        modal_force=project(f); d=H*gamma/2
        next_=[((2-l)*y-(1-d)*x+H**2*z/m)/(1+d) for x,y,z,l in zip(a,b,modal_force,lam)]
        physical=reconstruct(next_); v=[(z-x)/(2*H) for z,x in zip(physical,prev)]
        work=H*math.fsum(x*y for x,y in zip(f,v))
        loss=H*m*gamma*math.fsum(x*x for x in v)
        e=energy(p,current,physical); total_work+=work; total_loss+=loss
        assert e>=-1e-20 and loss>=0
        assert abs(e-initial-total_work+total_loss)<=max(initial,abs(total_work),total_loss,1e-25)*1e-8
        if forced: out.extend(f+physical+[e,work,loss])
        else: out.extend(physical+[e,loss])
        impulses=[x+H*y for x,y in zip(impulses,f)]
        a,b=b,next_; prev,current=current,physical
    if forced:
        assert math.isclose(math.fsum(impulses),sum(r[3]*1e-6 for r in job["pulses"]),rel_tol=1e-12,abs_tol=1e-15)
    return out

def frequencies(spec,modes):
    n,dx,m,t,l2,gamma=plan(spec)
    speed=math.sqrt(t*dx/m)
    out=[speed,math.sqrt(l2)]
    for k in modes:
        assert type(k) is int and 1<=k<n
        out.extend([k,k*speed/(2*n*dx),math.asin(math.sqrt(l2)*math.sin(math.pi*k/(2*n)))/(math.pi*H)])
    return out
