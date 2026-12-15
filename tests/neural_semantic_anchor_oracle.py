"""Independent shared-state teacher endpoint and joint trajectory reference."""
import math
from neural_latent_oracle import forward
from neural_latent_fixture import coords
from neural_factorized_oracle import base_velocity,residual,rows
from neural_heun_detail_oracle import unpatch
from neural_paired_trajectory_oracle import objective,loss,guard,evaluate

def patch(x,f,w,h):
    return [[x[3*((t*h+y+dy)*w+i+dx)+c] for dy in range(2) for dx in range(2) for c in range(3)]
            for t in range(f) for y in range(0,h,2) for i in range(0,w,2)]
def anchors(ck,bank):
    b=ck['base']['base'];z=b['latent'];out=[]
    for layout,start,x,y,a,c in bank:
        f,w,h=layout['frames'],layout['width'],layout['height']
        enc=lambda rgb:[v for p in patch(rgb,f,w,h) for v in forward(b['encoder'],p,b['hidden'],z)]
        mean=[(u+v)/2 for u,v in zip(enc(x),enc(y))]
        for t in (.25,.5):
            state=[(1-t)*v+t*u for v,u in zip(start,mean)]
            out.append((layout,state,x,y,a,c,t))
    return out
def endpoint(ck,layout,state,context,t,gain):
    cfg=ck['config'];z=cfg[2];b=ck['base']['base'];f,w,h=layout['frames'],layout['width'],layout['height'];per=w*h//4;n=per*f
    features=[state[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
    v=base_velocity(ck['base'],features,n,per)
    if gain:
        r=residual(ck['weights'],features,rows(context,cfg[1]),cfg,n,per,t)
        v=[u+gain*q for u,q in zip(v,r)]
    latent=[s+(1-t)*u for s,u in zip(state,v)]
    return unpatch([v for i in range(n) for v in forward(b['decoder'],latent[i*z:(i+1)*z],b['hidden'],12)],f,w,h)
def anchor_loss(ck,bank,spatial,temporal,pair,gain=1):
    out=[]
    for layout,state,x,y,a,b,t in bank:
        p=endpoint(ck,layout,state,a,t,gain);q=endpoint(ck,layout,state,b,t,gain)
        out.append(objective(p,q,x,y,layout,spatial,temporal,pair))
    return [math.fsum(r[0][i] for r in out)/len(out) for i in range(13)],out
def joint(ck,bank,anchor,steps,method,spatial,temporal,pair,weight):
    a=loss(ck,bank,steps,method,spatial,temporal,pair);b=anchor_loss(ck,anchor,spatial,temporal,pair)
    return [a[0][0]+weight*b[0][0],*a[0],*b[0]],a[1],b[1]
def eval_joint(base,fit,bank,steps,method,spatial,temporal,pair,weight):
    a=anchors(base,bank);args=(spatial,temporal,pair)
    neutral,n=anchor_loss(base,a,*args,0);prior,p=anchor_loss(base,a,*args);after,q=anchor_loss(fit,a,*args)
    swapped,_=anchor_loss(fit,[(l,s,x,y,c2,c1,t) for l,s,x,y,c1,c2,t in a],*args)
    free=evaluate(base,fit,bank,steps,method,*args)
    out={'free_'+k:free[v] for k,v in zip(('neutral','prior','fit','swapped','guard'),('neutral','before','after','swapped','guard_pass'))}
    out.update(anchor_neutral=neutral,anchor_prior=prior,anchor_fit=after,anchor_swapped=swapped,anchor_guard=[guard(p,q),guard(n,q)])
    out['joint']=[out['free_'+k][0]+weight*out['anchor_'+k][0] for k in ('neutral','prior','fit','swapped')]
    return out
