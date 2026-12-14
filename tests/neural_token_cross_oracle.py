"""Independent rectangular attention and conditional flow reference (stdlib)."""
import math
from neural_latent_oracle import noise,next_seed,forward
from neural_latent_fixture import patch,coords,unpatch
from neural_residual_attention_oracle import attention
from neural_heun_detail_oracle import metrics

def cross(w,x,ctx,a,z,mode):
    d,e=len(x[0]),len(ctx[0]);n,m=len(x),len(ctx)
    def project(rows,di,do,off):
        return [[math.fsum(v*w[off+j*di+k] for k,v in enumerate(row)) for j in range(do)] for row in rows]
    q=project(x,d,a,0);k=project(ctx,e,a,a*d);v=project(ctx,e,a,a*(d+e))
    h=[]
    for i in range(n):
        score=[math.fsum(u*v for u,v in zip(q[i],k[j]))/math.sqrt(a) if mode else 0 for j in range(m)]
        p=[math.exp(s-max(score)) for s in score];s=math.fsum(p);p=[v/s for v in p]
        h.append([math.fsum(p[j]*v[j][c] for j in range(m)) for c in range(a)])
    return [v for row in project(h,a,z,a*(d+2*e)) for v in row]

def init(d,e,a,z,s):
    w=[]
    for i in range(a*(d+2*e)):
        s=next_seed(s);w.append((2*s/2147483647-1)/math.sqrt(d if i<a*d else e))
    return w+[0.]*(a*z)

def rows(flat,width):
    return [flat[i:i+width] for i in range(0,len(flat),width)]

def base_velocity(base,x,n,per):
    b=base['base'];z=b['latent']
    v=[v for row in x for v in forward(b['prior'],row,b['prior_hidden'],z)]
    _,r=attention(base['weights'],x,n,z+6,base['attention'],z,per,base['mode'])
    return [u+v for u,v in zip(v,r)]

def bank(ck,data,seed,repeats):
    base=ck['base'];b=base['base'];z=b['latent'];e=ck['encoder']['cfg'][2]*ck['encoder']['cfg'][3]
    job=dict(data,conditions_q1000=[0]*(2*data['clips']));per=job['width']*job['height']//4;n=per*job['frames']
    lat=[forward(b['encoder'],x,b['hidden'],z) for x in patch(job)];out=[]
    for clip in range(job['clips']):
        target=[v for row in lat[clip*n:(clip+1)*n] for v in row]
        for _ in range(repeats):
            u,seed=noise(n*z,seed);seed=next_seed(seed);t=seed/2147483647
            path=[(1-t)*a+t*b for a,b in zip(u,target)]
            x=[path[i*z:(i+1)*z]+[t]+coords(job,clip*n+i) for i in range(n)]
            out.append((x,rows(data['contexts'][clip],e),base_velocity(base,x,n,per),[v-u for u,v in zip(u,target)]))
    return out

def loss(ck,bank,mode=None):
    z=ck['base']['base']['latent'];a=ck['attention'];mode=ck['mode'] if mode is None else mode
    total=0.;baseline=0.;count=0
    for x,ctx,v,y in bank:
        r=cross(ck['weights'],x,ctx,a,z,mode)
        baseline+=math.fsum((a-b)**2 for a,b in zip(v,y))
        total+=math.fsum((a+b-c)**2 for a,b,c in zip(v,r,y));count+=len(y)
    return baseline/count,total/count

def evaluate(ck,data,seed):
    b=bank(ck,data,seed,2);swapped=[(x,b[(i+2)%len(b)][1],v,y) for i,(x,c,v,y) in enumerate(b)]
    return [*loss(ck,b),loss(ck,swapped)[1],loss(ck,b,0)[1]]

def sample(ck,ctx,f,w,h,seed,steps,method,gain):
    base=ck['base'];b=base['base'];z=b['latent'];per=w*h//4;n=f*per;e=ck['encoder']['cfg'][2]*ck['encoder']['cfg'][3]
    layout=dict(frames=f,width=w,height=h,conditions_q1000=[0,0]);x,_=noise(n*z,seed);ctx=rows(ctx,e)
    def velocity(x,t):
        feat=[x[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
        v=base_velocity(base,feat,n,per)
        if gain:
            r=cross(ck['weights'],feat,ctx,ck['attention'],z,ck['mode']);v=[u+gain*q for u,q in zip(v,r)]
        return v
    for k in range(steps):
        t=k/steps;end=(k+1)/steps;dt=end-t;v=velocity(x,t);y=[u+dt*q for u,q in zip(x,v)]
        if method:
            v1=velocity(y,end);y=[u+dt*(q+r)/2 for u,q,r in zip(x,v,v1)]
        x=y
    return x,unpatch([forward(b['decoder'],x[i*z:(i+1)*z],b['hidden'],12) for i in range(n)],f,w,h)

def scores(ck,data,seeds,steps,method):
    f,w,h=data['frames'],data['width'],data['height'];stride=f*w*h*3;out=[]
    for i,c in enumerate(data['contexts']):
        truth=data['rgb8'][i*stride:(i+1)*stride]
        for seed in seeds:
            row=[i,seed]
            for ctx,gain in ((c,0),(c,1),(data['contexts'][(i+1)%data['clips']],1)):
                _,rgb=sample(ck,ctx,f,w,h,seed,steps,method,gain)
                row.extend(metrics(rgb,truth,f,w,h,1,1)[1:])
            out.append(row)
    return out
