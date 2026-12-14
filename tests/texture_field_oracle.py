"""Independent material field reference; pivoted elimination instead of Cholesky."""
import math
from mesh_transfer_check import display,inverse,evalc

def basis(x,y,z,mode):
    a=[1,x,y,z]
    if mode:a.extend([x*x,y*y,z*z,x*y,x*z,y*z])
    if mode==2:
        for q in (x,y,z):a.extend([math.sin(4*q),math.cos(4*q),math.sin(8*q),math.cos(8*q)])
    return a

def fit(x,y,wt,ridge):
    d=len(x[0]);n=len(x);total=math.fsum(wt)
    a=[[math.fsum(wt[k]*x[k][i]*x[k][j] for k in range(n))+(ridge*total if i==j and i else 0) for j in range(d)]+[math.fsum(wt[k]*x[k][i]*y[k][c] for k in range(n)) for c in range(3)] for i in range(d)]
    for i in range(d):
        p=max(range(i,d),key=lambda k:abs(a[k][i]));a[i],a[p]=a[p],a[i];q=a[i][i];assert abs(q)>1e-12;a[i]=[v/q for v in a[i]]
        for k in range(d):
            if k!=i:
                q=a[k][i];a[k]=[v-q*u for v,u in zip(a[k],a[i])]
    return [a[j][d+c] for c in range(3) for j in range(d)]

def predict(w,x):return [math.fsum(a*b for a,b in zip(w[c*len(x):(c+1)*len(x)],x)) for c in range(3)]
def clamp(x):return max(0,min(1,x))
def restore(j,rgb,obs,eligible,policy):
    area=j['width']*j['height'];n=len(obs);ids=j['ids'];faces=j['faces'];xyz=list(zip(*[iter(j['chart'])]*3));curves=j['curves'];e=j['exposure'];radius=policy['radius_q1000']/1000;horizon=policy['horizon'];blend=policy['blend_q1000']/1000;mode=policy['basis'];ridge=policy['ridge_q1000000']/1e6
    bank={}
    for i in range(n):
        if obs[i] and ids[i]:
            a=[inverse(curves[9*i+3*c:9*i+3*c+3],rgb[3*i+c],e) for c in range(3)]
            if all(ok for _,ok in a):bank[i]=[v for v,_ in a]
    def trained(samples,m,wt):
        return fit([basis(*xyz[k],m) for k in samples],[bank[k] for k in samples],wt,ridge)
    def select(samples):
        last=max(k//area for k in samples);past=[k for k in samples if k//area<last];held=[k for k in samples if k//area==last]
        if len(past)<6 or len(held)<4:return -1
        avg=[math.fsum(bank[k][c] for k in past)/len(past) for c in range(3)];base=math.fsum((v-b)**2 for k in held for v,b in zip(avg,bank[k]))/(3*len(held));best=min(.01,.85*base);chosen=-1
        for m,d in enumerate((4,10,22)):
            if len(past)<max(6,d):continue
            w=trained(past,m,[1]*len(past));err=math.fsum((clamp(v)-b)**2 for k in held for v,b in zip(predict(w,basis(*xyz[k],m)),bank[k]))/(3*len(held))
            if err<best:best=err;chosen=m
        return chosen
    out=bytearray(rgb);src=[0]*n;support=[0]*n;cache={};fits=0
    for i in range(n):
        if not(eligible[i] and ids[i] and blend) or (blend<1 and 255 in rgb[3*i:3*i+3]):continue
        f=i//area;key=(f,ids[i],faces[i]);samples=[k for k in bank if 0<f-k//area<=horizon and (ids[i],faces[i])==(ids[k],faces[k])]
        dist=lambda k:math.fsum((a-b)**2 for a,b in zip(xyz[k],xyz[i]))
        near=[k for k in samples if dist(k)<radius**2]
        if not near:continue
        if key not in cache:
            m=select(samples) if mode==3 else mode
            if m>=0 and len(samples)>=max(6,(4,10,22)[m]):cache[key]=(m,trained(samples,m,[1/(f-k//area) for k in samples]));fits+=1
            else:cache[key]=None
        if cache[key] is None:continue
        m,w=cache[key];col=predict(w,basis(*xyz[i],m));src[i]=min(near,key=lambda k:(dist(k),-k))+1;support[i]=len(samples)
        for c in range(3):
            v=evalc(curves[9*i+3*c:9*i+3*c+3],clamp(col[c]));k=3*i+c
            if blend<1:q=(rgb[k]/255)**2;base=q/((1-q)*e);v=base+blend*(v-base)
            out[k]=display(v,e)
    return bytes(out),src,support,fits
