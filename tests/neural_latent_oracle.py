"""Independent neural arithmetic and finite-difference oracle; standard library only."""
import math
from neural_latent_fixture import patch,coords,unpatch

def next_seed(s):return 16807*s%2147483647
def init(d,h,o,s):
    out=[]
    for i in range(h*(d+1)+o*(h+1)):
        s=next_seed(s);out.append((2*s/2147483647-1)/math.sqrt(d if i<h*(d+1) else h))
    return out

def forward(w,x,h,o):
    d=len(x);a=[]
    for i in range(h):
        row=w[i*(d+1):(i+1)*(d+1)]
        z=math.fsum(a*b for a,b in zip(row,x))+row[-1];a.append(z/(1+abs(z)))
    return [math.fsum(v*u for v,u in zip(w[h*(d+1)+i*(h+1):],a))+w[h*(d+1)+i*(h+1)+h] for i in range(o)]

def reconstruct(ck,x):
    h,z=ck['hidden'],ck['latent']
    return [forward(ck['decoder'],forward(ck['encoder'],a,h,z),h,12) for a in x]

def codec_loss(ck,job,temporal):
    x=patch(job);pred=reconstruct(ck,x)
    mse=math.fsum((a-b)**2 for u,v in zip(x,pred) for a,b in zip(u,v))/(12*len(x))
    per=job['width']*job['height']//4;frames=job['frames']
    pairs=[(i,i-per) for i in range(len(x)) if i//per%frames>0]
    change=math.fsum(((pred[i][c]-pred[k][c])-(x[i][c]-x[k][c]))**2 for i,k in pairs for c in range(12))/(12*len(pairs)) if pairs else 0
    return mse+temporal*change,mse,change

def noise(z,seed):
    x=[]
    for _ in range(z):seed=next_seed(seed);x.append(2*seed/2147483647-1)
    return x,seed

def bank(ck,job,seed,rep):
    h,z=ck['hidden'],ck['latent'];out=[]
    for i,x in enumerate(patch(job)):
        data=forward(ck['encoder'],x,h,z);c=coords(job,i)
        for k in range(rep):
            u,seed=noise(z,seed);seed=next_seed(seed);t=seed/2147483647
            out.append(([(1-t)*a+t*b for a,b in zip(u,data)]+[t]+c,[b-a for a,b in zip(u,data)]))
    return out

def prior_loss(ck,rows):
    z=ck['latent'];h=ck['prior_hidden']
    return math.fsum((a-b)**2 for x,y in rows for a,b in zip(forward(ck['prior'],x,h,z),y))/(len(rows)*z)

def sample(ck,f,w,h,c,seed,steps,method):
    z=ck['latent'];ph=ck['prior_hidden'];layout=dict(frames=f,width=w,height=h,conditions_q1000=c)
    n=f*w*h//4;lat=[];tokens=[]
    def velocity(x,t,c):return forward(ck['prior'],x+[t]+c,ph,z)
    for i in range(n):
        x,seed=noise(z,seed);coord=coords(layout,i)
        for k in range(steps):
            t=k/steps;end=(k+1)/steps;v=velocity(x,t,coord)
            y=[a+(end-t)*b for a,b in zip(x,v)]
            if method:
                v1=velocity(y,end,coord);y=[a+(end-t)*(b+c)/2 for a,b,c in zip(x,v,v1)]
            x=y
        lat.extend(x);tokens.append(forward(ck['decoder'],x,ck['hidden'],12))
    return lat,unpatch(tokens,f,w,h)
