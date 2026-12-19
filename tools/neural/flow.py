"""Symmetric, multiscale registration and local evidence for midpoint selection."""
import numpy as np

TILE = 8


def box(x,r):
    # Running sums in double to avoid accumulating row-dependent drift.
    for axis in (0,1):
        edge = [(0,0)]*x.ndim
        edge[axis] = (r+1,r)
        s = np.pad(x,edge,mode='edge').cumsum(axis=axis,dtype=np.float64)
        k = 2*r+1
        x = ((s[k:]-s[:-k]) if axis==0 else (s[:,k:]-s[:,:-k]))/k
    return x.astype('f')


def sample(x,u,v):
    h,w = x.shape[:2]
    u,v = u.clip(0,w-1),v.clip(0,h-1)
    i,j = u.astype('i'),v.astype('i')
    a,b = np.minimum(i+1,w-1),np.minimum(j+1,h-1)
    s,t = (u-i).astype('f'),(v-j).astype('f')
    if x.ndim==3:
        s,t = s[...,None],t[...,None]
    return (x[j,i]*(1-s)+x[j,a]*s)*(1-t)+(x[b,i]*(1-s)+x[b,a]*s)*t


def gradient(x):
    # Central differences also at the image boundary with repeated edges.
    z = np.pad(x,1,mode='edge')
    return (z[1:-1,2:]-z[1:-1,:-2])*.5,(z[2:,1:-1]-z[:-2,1:-1])*.5


def luma(rgb):
    return rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114


def pyramid(a,b):
    levels = [(a,b)]
    while min(a.shape)>=48 and len(levels)<5:
        a,b = (box(z,1).reshape(len(z)//2,2,z.shape[1]//2,2).mean(axis=(1,3))
               for z in (a,b))
        levels.append((a,b))
    flow = None
    for scale,(a,b) in reversed(list(enumerate(levels))):
        y,x = np.indices(a.shape,dtype='f')
        if flow is None:
            flow = np.zeros((*a.shape,2),'f')
        else:
            flow = 2*sample(flow,(x-.5)/2,(y-.5)/2)
        if not scale:
            coarse = flow.copy()
        # Solve B(p+d)-A(p-d) for the half displacement d. Use the gradient
        # of the two aligned planes together. Downweight high residuals.
        for _ in range(4 if scale else 2):
            u,v = flow[:,:,0],flow[:,:,1]
            left,right = sample(a,x-u,y-v),sample(b,x+u,y+v)
            gx,gy = gradient(left+right)
            err = left-right
            weight = 1/(1+np.abs(err)/32)
            xx,xy,yy,xt,yt = (box(weight*z,3) for z in
                                (gx*gx,gx*gy,gy*gy,gx*err,gy*err))
            xx += 4
            yy += 4
            det = xx*yy-xy*xy
            dx = (yy*xt-xy*yt)/det
            dy = (xx*yt-xy*xt)/det
            limit = np.maximum(1,np.hypot(dx,dy))
            flow = box(flow+np.stack((dx/limit,dy/limit),-1),1)
    return coarse,flow


def cells(a):
    h,w = a.shape[:2]
    return a.reshape(h//TILE,TILE,w//TILE,TILE,*a.shape[2:]).mean(axis=(1,3))


def candidates(left,right):
    a,b = left.astype('f'),right.astype('f')
    y,x = np.indices(a.shape[:2],dtype='f')
    coarse,fine = pyramid(luma(a),luma(b))
    def align(flow):
        u,v = flow[:,:,0],flow[:,:,1]
        return sample(a,x-u,y-v),sample(b,x+u,y+v)
    pairs = [(a,b),align(coarse),align(fine)]
    means = [(p+q)*.5 for p,q in pairs]
    # Features are invariant under reversal. Only the two endpoints enter.
    costs = [cells(np.abs(p-q).mean(axis=2)) for p,q in pairs]
    edges = [cells(np.hypot(*gradient(luma(p)))) for p in means]
    speed = cells(np.hypot(fine[:,:,0],fine[:,:,1]))
    correction = cells(np.abs(fine-coarse).sum(axis=2))
    variation = cells(sum(np.hypot(*gradient(fine[:,:,i])) for i in (0,1)))
    boundary = cells(((x<np.abs(fine[:,:,0]))|(y<np.abs(fine[:,:,1]))|
                      (x+np.abs(fine[:,:,0])>a.shape[1]-1)|
                      (y+np.abs(fine[:,:,1])>a.shape[0]-1)).astype('f'))
    evidence = np.stack([*costs,*edges,speed,correction,variation,boundary],-1)
    scale = np.array([16,16,16,12,12,12,4,1,.5,1],'f')
    return np.minimum(evidence/scale,12),np.stack(means,-1)


def fuse(means,weights):
    # Bilinear interpolation of confidence avoids hard seams between tiles.
    y,x = np.indices(means.shape[:2],dtype='f')
    w = sample(weights,(x+.5)/TILE-.5,(y+.5)/TILE-.5)
    return np.sum(means*w[:,:,None,:],axis=-1)
