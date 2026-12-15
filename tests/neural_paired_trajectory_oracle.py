"""Independent continuous decoded paired trajectory reference, no NEX helper reuse."""
import math
from neural_latent_oracle import noise,forward
from neural_latent_fixture import coords
from neural_factorized_oracle import residual,rows,base_velocity
from neural_heun_detail_oracle import unpatch,metrics

def bank(ck,data,seed,repeats):
    f,w,h=data['frames'],data['width'],data['height'];stride=f*w*h*3;n=f*w*h//4
    z=ck['config'][2];out=[];layout=dict(frames=f,width=w,height=h,conditions_q1000=[0,0])
    for i in range(1 if data['clips']==2 else data['clips']):
        j=(i+1)%data['clips'];a=data['contexts'][i];b=data['contexts'][j]
        x=[v/127.5-1 for v in data['rgb8'][i*stride:(i+1)*stride]]
        y=[v/127.5-1 for v in data['rgb8'][j*stride:(j+1)*stride]]
        assert a!=b and x!=y
        for _ in range(repeats):
            start,seed=noise(n*z,seed);out.append((layout,start,x,y,a,b))
    return out

def decode(ck,context,layout,start,steps,method,gain):
    c=ck['config'];z=c[2];base=ck['base'];b=base['base'];f,w,h=layout['frames'],layout['width'],layout['height'];per=w*h//4;n=f*per
    context=rows(context,c[1])
    def velocity(x,t):
        feat=[x[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
        v=base_velocity(base,feat,n,per)
        if gain:
            v=[u+gain*q for u,q in zip(v,residual(ck['weights'],feat,context,c,n,per,t))]
        return v
    x=start[:]
    for k in range(steps):
        t=k/steps;end=(k+1)/steps;dt=end-t;v=velocity(x,t);y=[u+dt*q for u,q in zip(x,v)]
        if method:
            q=velocity(y,end);y=[u+dt*(a+b)/2 for u,a,b in zip(x,v,q)]
        x=y
    decoded=[v for i in range(n) for v in forward(b['decoder'],x[i*z:(i+1)*z],b['hidden'],12)]
    return unpatch(decoded,f,w,h)

def objective(a,b,x,y,layout,spatial,temporal,pair_weight):
    f,w,h=layout['frames'],layout['width'],layout['height']
    qa=metrics(a,x,f,w,h,spatial,temporal);qb=metrics(b,y,f,w,h,spatial,temporal)
    delta=metrics([u-v for u,v in zip(a,b)],[u-v for u,v in zip(x,y)],f,w,h,spatial,temporal)
    avg=[(u+v)/2 for u,v in zip(qa,qb)]
    return [[avg[0]+pair_weight*delta[0],*avg,*delta],qa,qb]

def loss(ck,bank,steps,method,spatial,temporal,pair_weight,gain=1):
    result=[]
    for layout,start,x,y,a,b in bank:
        pa=decode(ck,a,layout,start,steps,method,gain);pb=decode(ck,b,layout,start,steps,method,gain)
        result.append(objective(pa,pb,x,y,layout,spatial,temporal,pair_weight))
    return [math.fsum(r[0][i] for r in result)/len(result) for i in range(13)],result

def guard(before,after,budget=0):
    return int(all(all(b[j][k]<=a[j][k]+budget for j in (1,2) for k in range(1,6))
                   and all(b[0][k]<=a[0][k]+budget for k in range(7,13))
                   for a,b in zip(before,after)))

def evaluate(base,fit,bank,steps,method,spatial,temporal,pair_weight):
    args=(steps,method,spatial,temporal,pair_weight)
    neutral,n=loss(base,bank,*args,0);before,b=loss(base,bank,*args);after,a=loss(fit,bank,*args)
    swapped,_=loss(fit,[(l,s,x,y,c2,c1) for l,s,x,y,c1,c2 in bank],*args)
    return dict(neutral=neutral,before=before,after=after,swapped=swapped,guard_pass=[guard(b,a),guard(n,a)])

def byte(x):
    return math.floor(127.5*(1+max(-1,min(1,x)))+.5)
def score(ck,bank,steps,method,spatial,temporal,pair_weight,gain):
    result=[]
    for layout,start,x,y,a,b in bank:
        pa=decode(ck,a,layout,start,steps,method,gain);pb=decode(ck,b,layout,start,steps,method,gain)
        result.append(objective(*[[byte(v) for v in r] for r in (pa,pb,x,y)],layout,spatial,temporal,pair_weight))
    return [math.fsum(r[0][i] for r in result)/len(result) for i in range(13)],result
def select(base,fit,bank,steps,method,spatial,temporal,pair_weight):
    args=(steps,method,spatial,temporal,pair_weight)
    n,nrows=score(base,bank,*args,0);p,prows=score(base,bank,*args,1)
    best=n[0];choice=0;trials=[]
    if guard(nrows,prows) and p[0]<best:choice,best=-1,p[0]
    for i in range(1,5):
        q,rows=score(fit,bank,*args,i/4)
        ng,pg=guard(nrows,rows),guard(prows,rows);trials.append([250*i,ng,pg,*q])
        if ng and pg and q[0]<best and q[0]<p[0]:choice,best=i*250,q[0]
    return dict(choice_q1000=choice,neutral=n,prior=p,trials=trials)
def confirm(base,fit,bank,steps,method,spatial,temporal,pair_weight,choice):
    args=(steps,method,spatial,temporal,pair_weight)
    n,nrows=score(base,bank,*args,0);p,prows=score(base,bank,*args,1)
    if choice==-1:q,rows=p,prows
    elif choice==0:q,rows=n,nrows
    else:q,rows=score(fit,bank,*args,choice/1000)
    return dict(choice_q1000=choice,neutral=n,prior=p,chosen=q,guard_pass=[guard(nrows,rows),guard(prows,rows)])
