"""Independent clip dataset, with disjoint conditions and small spatial/temporal variation."""
def clips(conditions,frames=2,w=4,h=4):
    rgb=[]
    for a,b in conditions:
        for f in range(frames):
            t=2*(f+.5)/frames-1
            for y in range(h):
                for x in range(w):
                    u=2*(x+.5)/w-1;v=2*(y+.5)/h-1
                    colors=(.5+.15*a+.10*u+.06*t*b,.48+.12*b+.08*v+.06*t*a,.50+.08*a*b+.09*u*v+.05*t)
                    rgb.extend(int(255*max(0,min(1,c))+.5) for c in colors)
    return dict(schema='nex-latent-clips/1',clips=len(conditions),frames=frames,width=w,height=h,conditions_q1000=[int(1000*x) for p in conditions for x in p],rgb8=rgb)

def fixture():
    train=clips([(-1,-1),(-1,1),(1,-1),(1,1)])
    held=clips([(0,0),(.5,-.5)])
    p=dict(hidden=8,latent=4,prior_hidden=12,seed=42,codec_steps=32,prior_steps=48,codec_rate_q1000=500,prior_rate_q1000=500,temporal_q1000=500,noise_repeats=2)
    return train,held,p

def patch(job):
    w,h,f,n=job['width'],job['height'],job['frames'],job['clips'];rgb=job['rgb8']
    x=[]
    for frame in range(n*f):
        for y in range(0,h,2):
            for u in range(0,w,2):
                x.append([rgb[3*((frame*h+y+dy)*w+u+dx)+c]/127.5-1 for dy in range(2) for dx in range(2) for c in range(3)])
    return x

def coords(job,i):
    w,h=job['width']//2,job['height']//2;per=w*h;f=job['frames']
    c=i//(per*f);j=i%per;t=i//per%f
    return [v/1000 for v in job['conditions_q1000'][2*c:2*c+2]]+[2*(j%w+.5)/w-1,2*(j//w+.5)/h-1,2*(t+.5)/f-1]

def unpatch(tokens,f,w,h):
    out=[0]*(f*w*h*3);n=0
    for t in range(f):
        for y in range(0,h,2):
            for x in range(0,w,2):
                k=0
                for dy in range(2):
                    for dx in range(2):
                        for c in range(3):
                            out[3*((t*h+y+dy)*w+x+dx)+c]=int(127.5*(1+max(-1,min(1,tokens[n][k])))+.5);k+=1
                n+=1
    return out
