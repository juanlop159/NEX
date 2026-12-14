"""Independent scalar forward for stacked factorized multimodal residuals."""
import math
from neural_latent_oracle import next_seed,forward as mlp,noise
from neural_latent_fixture import coords,unpatch
from neural_residual_attention_oracle import attention
from neural_token_cross_oracle import cross,rows,base_velocity,bank
from neural_heun_detail_oracle import metrics

def part_size(c,kind):
    d,e,z,h,a,heads,layers,ff=c
    if kind==2:return 3*h+heads*a*(h+2*e+h)
    if kind==3:return 3*h+ff*(h+1)+h*(ff+1)
    return 3*h+heads*a*4*h
def offsets(c):
    d,e,z,h,a,heads,layers,ff=c;off=d*h
    for l in range(layers):
        for k in range(4):
            yield l,k,off
            off+=part_size(c,k)
def size(c):
    d,e,z,h,a,heads,layers,ff=c
    return d*h+layers*sum(part_size(c,k) for k in range(4))+z*h
def init(c,seed):
    w=[]
    for i in range(size(c)-c[2]*c[3]):
        seed=next_seed(seed);w.append((2*seed/2147483647-1)/math.sqrt(c[3]))
    w.extend([0.]*(c[2]*c[3]))
    for l,k,off in offsets(c):w[off:off+3*c[3]]=[0.]*(3*c[3])
    return w
def project(w,x,d,o):
    return [[math.fsum(v*w[j*d+k] for k,v in enumerate(r)) for j in range(o)] for r in x]
def residual(w,x,ctx,c,n,per,t):
    d,e,z,h,a,heads,layers,ff=c;assert len(w)==size(c)
    x=project(w,x,d,h)
    for l,k,off in offsets(c):
        nw=w[off:off+3*h];u=[]
        for r in x:
            inv=1/math.sqrt(math.fsum(v*v for v in r)/h+1e-5)
            u.append([(1+nw[j]+t*nw[h+j])*v*inv+nw[2*h+j] for j,v in enumerate(r)])
        off+=3*h
        if k==3:
            v=[mlp(w[off:off+ff*(h+1)+h*(ff+1)],r,ff,h) for r in u]
        else:
            width=a*(h+2*e+h) if k==2 else a*4*h
            heads_out=[]
            for j in range(heads):
                hw=w[off+j*width:off+(j+1)*width]
                if k==2:y=cross(hw,u,ctx,a,h,1)
                else:_,y=attention(hw,u,n,h,a,h,per,4+k)
                heads_out.append(y)
            v=rows([math.fsum(q[i] for q in heads_out)/heads for i in range(n*h)],h)
        x=[[a+b for a,b in zip(r,s)] for r,s in zip(x,v)]
    return [v for r in project(w[-h*z:],x,h,z) for v in r]
def loss(ck,bank_rows,per):
    c=ck['config'];z=c[2];total=base=0.;count=0
    for x,ctx,v,y in bank_rows:
        r=residual(ck['weights'],x,ctx,c,len(x),per,x[0][z])
        base+=math.fsum((a-b)**2 for a,b in zip(v,y))
        total+=math.fsum((a+b-c)**2 for a,b,c in zip(v,r,y));count+=len(y)
    return base/count,total/count
def evaluate(ck,data,seed):
    b=bank(ck,data,seed,2);per=data['width']*data['height']//4
    swapped=[(x,b[(i+2)%len(b)][1],v,y) for i,(x,c,v,y) in enumerate(b)]
    return [*loss(ck,b,per),loss(ck,swapped,per)[1]]
def sample(ck,ctx,f,w,h,seed,steps,method,gain):
    c=ck['config'];b=ck['base']['base'];z=c[2];per=w*h//4;n=per*f
    x,_=noise(n*z,seed);ctx=rows(ctx,c[1]);job=dict(frames=f,width=w,height=h,conditions_q1000=[0,0])
    def velocity(x,t):
        feat=[x[i*z:(i+1)*z]+[t]+coords(job,i) for i in range(n)]
        v=base_velocity(ck['base'],feat,n,per)
        if gain:
            r=residual(ck['weights'],feat,ctx,c,n,per,t);v=[u+gain*q for u,q in zip(v,r)]
        return v
    for k in range(steps):
        t=k/steps;end=(k+1)/steps;dt=end-t;v=velocity(x,t);y=[u+dt*q for u,q in zip(x,v)]
        if method:
            v1=velocity(y,end);y=[u+dt*(q+r)/2 for u,q,r in zip(x,v,v1)]
        x=y
    return x,unpatch([mlp(b['decoder'],x[i*z:(i+1)*z],b['hidden'],12) for i in range(n)],f,w,h)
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
