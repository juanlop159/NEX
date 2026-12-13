"""Independent constrained midpoint integration and exact exterior RGB merge."""
from ca_oracle import conditions,rng,forward,features,color

def guided(shape,w,seed,shift,speed,steps,reference,mask,palette):
    c=conditions(shape,shift,speed);noise=rng(seed,len(c));h=1/steps
    known=[sum(v*k for v,k in zip(reference[3*i:3*i+3],(.2126,.7152,.0722)))/255 for i in range(len(c))]
    def constrain(x,t):return [a if m else (1-t)*u+t*b for a,m,u,b in zip(x,mask,noise,known)]
    z=noise.copy()
    for i in range(steps):
        t=i*h;z=constrain(z,t);v=forward(shape,features(z,c,t),w)
        mid=constrain([a+h*b/2 for a,b in zip(z,v)],t+h/2)
        v=forward(shape,features(mid,c,t+h/2),w);z=[a+h*b for a,b in zip(z,v)]
    generated=color(constrain(z,1),palette)
    return bytes(a if mask[i//3] else b for i,(a,b) in enumerate(zip(generated,reference)))
