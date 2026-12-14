"""Independent scalar attention, shared clip bank and flow sampling reference."""
import math
from neural_latent_oracle import forward,noise,next_seed
from neural_latent_fixture import patch,coords,unpatch

def allowed(i,j,per,mode):
    if mode==1:return i==j
    if mode==4:return i//per==j//per
    if mode==5:return i%per==j%per
    return True

def attention(w,x,n,d,a,z,per,mode):
    def proj(rows,di,do,offset):
        return [[math.fsum(v*w[offset+j*di+k] for k,v in enumerate(row)) for j in range(do)] for row in rows]
    q,k,v=[proj(x,d,a,i*a*d) for i in range(3)]
    probs=[];ctx=[]
    for i in range(n):
        score=[math.fsum(u*v for u,v in zip(q[i],k[j]))/math.sqrt(a) if mode>=3 else 0 for j in range(n)]
        high=max(score[j] for j in range(n) if allowed(i,j,per,mode))
        p=[math.exp(score[j]-high) if allowed(i,j,per,mode) else 0 for j in range(n)]
        total=math.fsum(p);p=[v/total for v in p];probs.extend(p)
        ctx.append([math.fsum(p[j]*v[j][c] for j in range(n)) for c in range(a)])
    return probs,[v for row in proj(ctx,a,z,3*a*d) for v in row]

def init(d,a,z,s):
    w=[]
    for i in range(3*a*d):
        s=next_seed(s);w.append((2*s/2147483647-1)/math.sqrt(d))
    return w+[0]*(a*z)

def bank(base,job,seed,repeats):
    z=base['latent'];h=base['hidden'];n=job['frames']*job['width']*job['height']//4
    lat=[forward(base['encoder'],x,h,z) for x in patch(job)]
    result=[]
    for clip in range(job['clips']):
        data=[v for row in lat[clip*n:(clip+1)*n] for v in row]
        for _ in range(repeats):
            u,seed=noise(n*z,seed);seed=next_seed(seed);t=seed/2147483647
            path=[(1-t)*a+t*b for a,b in zip(u,data)]
            x=[path[i*z:(i+1)*z]+[t]+coords(job,clip*n+i) for i in range(n)]
            b=[v for row in x for v in forward(base['prior'],row,base['prior_hidden'],z)]
            result.append((x,b,[v-u for u,v in zip(u,data)]))
    return result

def losses(ck,rows,n,per):
    z=ck['base']['latent'];a=ck['attention'];before=after=0
    for x,b,y in rows:
        _,r=attention(ck['weights'],x,n,z+6,a,z,per,ck['mode'])
        before+=math.fsum((u-v)**2 for u,v in zip(b,y))
        after+=math.fsum((u+q-v)**2 for u,q,v in zip(b,r,y))
    return before/(len(rows)*n*z),after/(len(rows)*n*z)

def sample(ck,f,w,h,c,seed,steps,method,gain):
    base=ck['base'];z=base['latent'];a=ck['attention'];per=w*h//4;n=f*per
    layout=dict(frames=f,width=w,height=h,conditions_q1000=c)
    x,_=noise(n*z,seed)
    def velocity(x,t):
        rows=[x[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
        b=[v for row in rows for v in forward(base['prior'],row,base['prior_hidden'],z)]
        if not gain:return b
        _,r=attention(ck['weights'],rows,n,z+6,a,z,per,ck['mode'])
        return [v+gain*u for v,u in zip(b,r)]
    for k in range(steps):
        t=k/steps;end=(k+1)/steps;v=velocity(x,t)
        y=[a+(end-t)*b for a,b in zip(x,v)]
        if method:
            v1=velocity(y,end);y=[a+(end-t)*(b+c)/2 for a,b,c in zip(x,v,v1)]
        x=y
    tokens=[forward(base['decoder'],x[i*z:(i+1)*z],base['hidden'],12) for i in range(n)]
    return x,unpatch(tokens,f,w,h)
