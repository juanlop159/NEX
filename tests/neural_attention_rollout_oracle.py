"""Independent differentiable-rollout forward objective; finite differences supply the derivative oracle."""
import math
from neural_latent_fixture import patch,coords
from neural_latent_oracle import noise,forward
from neural_residual_attention_oracle import attention

def bank(ck,job,seed,repeats):
    base=ck['base'];z=base['latent'];n=job['frames']*job['width']*job['height']//4
    targets=patch(job);rows=[]
    for i in range(job['clips']):
        layout=dict(frames=job['frames'],width=job['width'],height=job['height'],conditions_q1000=job['conditions_q1000'][2*i:2*i+2])
        for _ in range(repeats):
            x,seed=noise(n*z,seed)
            rows.append((layout,x,[v for a in targets[i*n:(i+1)*n] for v in a]))
    return rows

def trajectory(ck,layout,start,steps):
    base=ck['base'];z=base['latent'];a=ck['attention'];per=layout['width']*layout['height']//4;n=per*layout['frames']
    x=start[:]
    for k in range(steps):
        t=k/steps;features=[x[i*z:(i+1)*z]+[t]+coords(layout,i) for i in range(n)]
        b=[v for r in features for v in forward(base['prior'],r,base['prior_hidden'],z)]
        _,r=attention(ck['weights'],features,n,z+6,a,z,per,ck['mode'])
        x=[v+(u+r)/steps for v,u,r in zip(x,b,r)]
    return [v for i in range(n) for v in forward(base['decoder'],x[i*z:(i+1)*z],base['hidden'],12)]

def loss(ck,rows,steps,temporal):
    ms=[];cs=[]
    for layout,start,target in rows:
        y=trajectory(ck,layout,start,steps);stride=layout['width']*layout['height']*3
        ms.append(math.fsum((a-b)**2 for a,b in zip(y,target))/len(y))
        cs.append(math.fsum(((y[i]-y[i-stride])-(target[i]-target[i-stride]))**2 for i in range(stride,len(y)))/(len(y)-stride) if len(y)>stride else 0.)
    m=math.fsum(ms)/len(rows);c=math.fsum(cs)/len(rows)
    return [m+temporal*c,m,c]
