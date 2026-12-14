"""Independent full-trajectory forward oracle: finite differences for the adjoint."""
import math
from neural_latent_fixture import coords
from neural_latent_oracle import forward
from neural_residual_attention_oracle import attention
from neural_attention_rollout_oracle import bank

def latent(ck,layout,start,steps,method,gain=1):
    b=ck['base'];z=b['latent'];a=ck['attention'];per=layout['width']*layout['height']//4;n=per*layout['frames']
    def velocity(x,t):
        features=[x[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
        base=[v for r in features for v in forward(b['prior'],r,b['prior_hidden'],z)]
        if not gain:return base
        _,res=attention(ck['weights'],features,n,z+6,a,z,per,ck['mode'])
        return [v+gain*r for v,r in zip(base,res)]
    x=start[:]
    for k in range(steps):
        t=k/steps;end=(k+1)/steps;dt=end-t
        v=velocity(x,t);proposal=[a+dt*b for a,b in zip(x,v)]
        if method:
            u=velocity(proposal,end);proposal=[a+dt*(b+c)/2 for a,b,c in zip(x,v,u)]
        x=proposal
    return x

def unpatch(tokens,f,w,h):
    out=[0.]*(f*w*h*3);i=0
    for t in range(f):
        for y in range(0,h,2):
            for x in range(0,w,2):
                for dy in range(2):
                    for dx in range(2):
                        for c in range(3):
                            out[3*((t*h+y+dy)*w+x+dx)+c]=tokens[i];i+=1
    assert i==len(tokens)
    return out

def metrics(y,x,f,w,h,spatial,temporal):
    assert len(y)==len(x)==f*w*h*3
    rgb=math.fsum((a-b)**2 for a,b in zip(y,x))/len(y)
    edge=[];change=[];seam=[];inside=[]
    for t in range(f):
        for j in range(h):
            for k in range(w):
                for c in range(3):
                    i=3*((t*h+j)*w+k)+c
                    for axis,p,stride in ((0,k,3),(1,j,3*w)):
                        if p:
                            e=((y[i]-y[i-stride])-(x[i]-x[i-stride]))**2
                            edge.append(e);(seam if p%2==0 else inside).append(e)
                    if t:
                        stride=3*w*h
                        change.append(((y[i]-y[i-stride])-(x[i]-x[i-stride]))**2)
    mean=lambda a:math.fsum(a)/len(a) if a else 0.
    e,t,s,p=map(mean,(edge,change,seam,inside))
    return [rgb+spatial*e+temporal*t,rgb,e,t,s,p]

def loss(ck,rows,steps,method,spatial,temporal,gain=1):
    b=ck['base'];z=b['latent'];all_metrics=[]
    for layout,start,target in rows:
        x=latent(ck,layout,start,steps,method,gain)
        decoded=[v for i in range(0,len(x),z) for v in forward(b['decoder'],x[i:i+z],b['hidden'],12)]
        f,w,h=layout['frames'],layout['width'],layout['height']
        y=unpatch(decoded,f,w,h);t=unpatch(target,f,w,h)
        all_metrics.append(metrics(y,t,f,w,h,spatial,temporal))
    return [math.fsum(r[i] for r in all_metrics)/len(rows) for i in range(6)]
