"""Independent clip-coupled latent flow layout, scoring and sampling."""
import math
from neural_latent_fixture import patch,coords,unpatch
from neural_latent_oracle import forward,noise,next_seed

def cuboids(lat,job):
    per=job['width']*job['height']//4;f=job['frames'];n=job['clips']
    return [[v for t in range(f) for v in lat[(c*f+t)*per+i]] for c in range(n) for i in range(per)]

def spatial(job,i):
    per=job['width']*job['height']//4;clip,p=divmod(i,per)
    return coords(job,clip*per*job['frames']+p)[:4]

def joint_bank(ck,job,seed,repeats):
    assert ck['frames']==job['frames']
    z,h=ck['latent'],ck['hidden'];lat=[forward(ck['encoder'],x,h,z) for x in patch(job)];rows=[]
    for i,data in enumerate(cuboids(lat,job)):
        c=spatial(job,i)
        for k in range(repeats):
            u,seed=noise(len(data),seed);seed=next_seed(seed);t=seed/2147483647
            rows.append(([(1-t)*a+t*b for a,b in zip(u,data)]+[t]+c,[b-a for a,b in zip(u,data)]))
    return rows

def joint_loss(ck,rows):
    d=ck['frames']*ck['latent'];h=ck['prior_hidden']
    return math.fsum((a-b)**2 for x,y in rows for a,b in zip(forward(ck['prior'],x,h,d),y))/(len(rows)*d)

def joint_sample(ck,w,h,c,seed,steps,method):
    z=ck['latent'];f=ck['frames'];ph=ck['prior_hidden'];per=w*h//4;d=f*z
    job=dict(clips=1,frames=f,width=w,height=h,conditions_q1000=c)
    start,_=noise(f*per*z,seed)
    lat=[[0]*z for _ in range(f*per)];tokens=[None]*(f*per)
    def velocity(x,t,c):return forward(ck['prior'],x+[t]+c,ph,d)
    for i,x in enumerate(cuboids([start[k:k+z] for k in range(0,len(start),z)],job)):
        coord=spatial(job,i)
        for k in range(steps):
            t=k/steps;end=(k+1)/steps;v=velocity(x,t,coord)
            y=[a+(end-t)*b for a,b in zip(x,v)]
            if method:
                v1=velocity(y,end,coord);y=[a+(end-t)*(b+c)/2 for a,b,c in zip(x,v,v1)]
            x=y
        for k in range(f):
            a=x[k*z:(k+1)*z];lat[k*per+i]=a
            tokens[k*per+i]=forward(ck['decoder'],a,ck['hidden'],12)
    return [v for a in lat for v in a],unpatch(tokens,f,w,h)

def pixel_metrics(rgb,truth,f,w,h):
    assert len(rgb)==len(truth)==f*w*h*3
    stride=w*h*3
    sse=sum((a-b)**2 for a,b in zip(rgb,truth))
    change=sum(((rgb[i]-rgb[i-stride])-(truth[i]-truth[i-stride]))**2 for i in range(stride,len(rgb)))
    return sse,change
