"""Independent scalar reference for the experimental conditional flow."""
import math
M=2147483647

def draws(seed,count):
    vals=[]
    for _ in range(count):
        seed=seed*16807%M;vals.append(seed/M)
    return seed,vals

def initial(seed):return [(2*x-1)*.15 for x in draws(seed,147)[1]]
def target(x,y,time,shift,palette):
    s=1/(1+6*((x-.4*time-.32*shift)**2+(y+.22*time)**2))
    return [.08+s*(.48+.27*palette),.12+s*(.48-.16*palette),.55-s*(.24+.12*palette)+.05*x]
def features(x,y,time,shift,palette,t,z):
    return [1,x,y,time,shift,palette,x*x,y*y,x*time,y*time,x*shift,t,*z]
def sample(seed):
    seed,a=draws(seed,9)
    x,y=2*a[0]-1,2*a[1]-1
    time,shift,palette=[math.floor(v*3)-1 for v in a[2:5]];t=a[5]
    clean=target(x,y,time,shift,palette);noise=a[6:]
    return seed,features(x,y,time,shift,palette,t,[(1-t)*n+t*c for n,c in zip(noise,clean)]),[c-n for n,c in zip(noise,clean)]
def forward(w,f):
    h=[math.fsum(a*b for a,b in zip(w[j*15:j*15+15],f)) for j in range(8)]
    h=[z/(1+abs(z)) for z in h]
    return [w[120+9*c]-f[12+c]+math.fsum(a*b for a,b in zip(w[121+9*c:129+9*c],h)) for c in range(3)]
def finite_difference(seed=17):
    w=initial(seed);_,f,v=sample(71)
    def loss(a):return math.fsum((x-y)**2 for x,y in zip(forward(a,f),v))/3
    result=[]
    for i in range(len(w)):
        a=w.copy();b=w.copy();a[i]+=1e-6;b[i]-=1e-6
        result.append((loss(a)-loss(b))/2e-6)
    return result

def pixel(w,x,y,time,shift,palette,seed,at,steps):
    z=draws((seed+104729*(at+1))%M or 1,3)[1];h=1/steps
    for i in range(steps):
        t=i*h;v=forward(w,features(x,y,time,shift,palette,t,z))
        mid=[a+h*b/2 for a,b in zip(z,v)]
        v=forward(w,features(x,y,time,shift,palette,t+h/2,mid))
        z=[a+h*b for a,b in zip(z,v)]
    return z

def error(w,steps):
    errors=[]
    for time in (-.5,.5):
        for j in range(4):
            for i in range(4):
                x,y=(2*i+1)/4-1,(2*j+1)/4-1
                z=pixel(w,x,y,time,.35,-.45,71,j*4+i,steps)
                errors.extend((a-b)**2 for a,b in zip(z,target(x,y,time,.35,-.45)))
    return math.fsum(errors)/len(errors)

def frame(w,side,time,shift,palette,seed,steps):
    out=[]
    for j in range(side):
        for i in range(side):
            z=pixel(w,(2*i+1)/side-1,(2*j+1)/side-1,time,shift,palette,seed,j*side+i,steps)
            out.extend(math.floor(255*max(0,min(1,v))+.5) for v in z)
    return bytes(out)
