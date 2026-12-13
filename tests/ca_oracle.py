"""Independent stdlib reference for the joint convolution-attention flow."""
import math
from st_oracle import conv,derivative
SIZES=(58,15,6,6,6,6)
def split(w):
    at=0;out=[]
    for n in SIZES:out.append(w[at:at+n]);at+=n
    return out
def rng(seed,n):
    a=[]
    for _ in range(n):seed=seed*16807%2147483647;a.append(seed/2147483647)
    return a
def init(seed=17):return [(2*v-1)*.15 for v in rng(seed,97)]
def conditions(shape,shift,speed):
    t,h,w=shape;out=[]
    for z in range(t):
        time=2*z/max(1,t-1)-1
        for y in range(h):
            for x in range(w):out.append(((2*x+1)/w-1-.3*shift-.4*speed*time,(2*y+1)/h-1+.15*time))
    return out
def target(coords):return [.12+.75/(1+5*(a*a+b*b)) for a,b in coords]
def features(z,coords,t):return [v for a,(x,y) in zip(z,coords) for v in (a,t,x,y)]
def sample(shape,seed,shift,speed,t):
    coords=conditions(shape,shift,speed);y=target(coords);u=rng(seed,len(y))
    return features([(1-t)*a+t*b for a,b in zip(u,y)],coords,t),[b-a for a,b in zip(u,y)]
def project(rows,w):return [[w[3*j]+sum(a*b for a,b in zip(r,w[3*j+1:3*j+3])) for j in range(2)] for r in rows]
def forward(shape,x,w):
    a,b,q,k,v,o=split(w);pre=conv(shape,x,a,4,2);h=[u/(1+abs(u)) for u in pre]
    area=shape[1]*shape[2];tokens=[[math.fsum(h[2*(f*area+i)+c] for i in range(area))/area for c in range(2)] for f in range(shape[0])]
    q,k,v=(project(tokens,u) for u in (q,k,v));att=[]
    for qi in q:
        scores=[math.fsum(a*b for a,b in zip(qi,ki))/math.sqrt(2) for ki in k];peak=max(scores)
        p=[math.exp(s-peak) for s in scores];s=math.fsum(p)
        att.append([math.fsum(pj*vj[c] for pj,vj in zip(p,v))/s for c in range(2)])
    context=project(att,o);out=[u+context[i//(2*area)][i%2] for i,u in enumerate(h)]
    return [u-v for u,v in zip(conv(shape,out,b,2,1),x[::4])]
def mse(a,b):return math.fsum((x-y)**2 for x,y in zip(a,b))/len(a)
def gradient():
    shape=(3,3,3);x,y=sample(shape,71,.35,-.45,.4)
    return derivative(lambda w:mse(forward(shape,x,w),y),init())
def input_gradient():
    shape=(3,3,3);x,_=sample(shape,71,.35,-.45,.4);dy=[(i%7-3)/5 for i in range(27)]
    return derivative(lambda v:math.fsum(a*b for a,b in zip(forward(shape,v,init()),dy)),x)
def generate(shape,w,seed,shift,speed,steps):
    c=conditions(shape,shift,speed);z=rng(seed,len(c));h=1/steps
    for i in range(steps):
        t=i*h;v=forward(shape,features(z,c,t),w);v=forward(shape,features([a+h*b/2 for a,b in zip(z,v)],c,t+h/2),w)
        z=[a+h*b for a,b in zip(z,v)]
    return z
def color(z,palette):
    return bytes(math.floor(palette[c]*(1-max(0,min(1,a)))+palette[c+3]*max(0,min(1,a))+.5) for a in z for c in range(3))
