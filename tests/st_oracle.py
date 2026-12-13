"""Independent direct-coordinate convolution and numerical derivative oracle."""
import math
OFFSETS=((0,0,0),(0,0,-1),(0,0,1),(0,-1,0),(0,1,0),(-1,0,0),(1,0,0))
def conv(shape,x,w,ci,co):
    t,h,width=shape;out=[];stride=1+7*ci
    for z in range(t):
        for y in range(h):
            for xx in range(width):
                for o in range(co):
                    terms=[w[o*stride]]
                    for k,(dz,dy,dx) in enumerate(OFFSETS):
                        zz,yy,xxx=z+dz,y+dy,xx+dx
                        if 0<=zz<t and 0<=yy<h and 0<=xxx<width:
                            at=((zz*h+yy)*width+xxx)*ci
                            terms.extend(w[o*stride+1+k*ci+c]*x[at+c] for c in range(ci))
                    out.append(math.fsum(terms))
    return out

def derivative(f,a,eps=1e-6):
    out=[]
    for i in range(len(a)):
        b=a.copy();c=a.copy();b[i]+=eps;c[i]-=eps
        out.append((f(b)-f(c))/(2*eps))
    return out

def conv_fixture(shape,ci,co):
    n=math.prod(shape);x=[(i%11-5)/8 for i in range(n*ci)]
    w=[(i%7-3)/16 for i in range(co*(1+7*ci))];dy=[(i%5-2)/4 for i in range(n*co)]
    def loss(a,b):return math.fsum(u*v for u,v in zip(conv(shape,a,b,ci,co),dy))
    return conv(shape,x,w,ci,co)+derivative(lambda a:loss(a,w),x)+derivative(lambda a:loss(x,a),w)

def init(seed):
    w=[]
    for _ in range(31):
        seed=seed*16807%2147483647;w.append((2*seed/2147483647-1)*.1)
    return w

def sample(shape,seed,shift,speed):
    t,h,w=shape;x=[];target=[]
    for z in range(t):
        time=2*z/max(1,t-1)-1
        for y in range(h):
            for i in range(w):
                u=(2*i+1)/w-1;v=(2*y+1)/h-1
                clean=.15+.7/(1+5*((u-shift*.3-speed*time*.4)**2+(v+.15*time)**2))
                seed=seed*16807%2147483647
                target.append(clean);x.append(clean+.30*(2*seed/2147483647-1))
    return x,target

def predict(shape,x,w):
    h=conv(shape,x,w[:16],1,2);h=[v/(1+abs(v)) for v in h]
    return [a+b for a,b in zip(x,conv(shape,h,w[16:],2,1))]
def mse(a,b):return math.fsum((x-y)**2 for x,y in zip(a,b))/len(a)
def network_gradient():
    shape=(3,4,4);x,y=sample(shape,71,.35,-.45)
    return derivative(lambda w:mse(predict(shape,x,w),y),init(17))
