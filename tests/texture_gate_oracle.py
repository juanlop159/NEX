"""Independent softmax mixture using direct-root historical expert oracle."""
import math
from texture_memory_oracle import restore

def probs(w,x):
    logits=[math.fsum(a*b for a,b in zip(w[9*k:9*k+9],x)) for k in range(3)]
    e=[math.exp(v-max(logits)) for v in logits];return [v/math.fsum(e) for v in e]

def mixture(p,colors):return [math.fsum(p[k]*colors[3*k+c] for k in range(3)) for c in range(3)]

def apply(j,base,obs,eligible,ck,method):
    policy=dict(radius_q1000=450,horizon=4,blend_q1000=1000,threshold_q1000=180)
    m=restore(j,base,obs,eligible,dict(policy,method=1),raw_variance=True);g=restore(j,base,obs,eligible,dict(policy,method=4),raw_variance=True)
    out=bytearray(base);mix=bytearray([255,0,0]*len(obs))
    for i in range(len(obs)):
        if not(eligible[i] and j['ids'][i] and m[1][i]):continue
        a,b,c=(r[3*i:3*i+3] for r in (base,m[0],g[0]));delta=lambda x,y:sum(abs(v-w) for v,w in zip(x,y))/765
        x=[1,min(1,20*m[3][i]),min(1,m[2][i]/8),int(g[1][i]>0),min(1,g[2][i]/8),delta(a,b),delta(a,c),delta(b,c),min(1,20*m[3][i])*delta(a,b)]
        p=probs(ck['weights'],x) if method else ck['constant'];y=mixture(p,[v/255 for r in (a,b,c) for v in r]);out[3*i:3*i+3]=bytes(math.floor(255*v+.5) for v in y);mix[3*i:3*i+3]=bytes(math.floor(255*v+.5) for v in p)
    return bytes(out),bytes(mix),m[1],g[1]
