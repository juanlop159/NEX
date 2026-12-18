"""Rebuild the tiny NEX midpoint selector on generated textures only. CPU, offline."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from flow import box, candidates, sample

SEED = 55217


def scene(rng,n=128):
    y,x = np.indices((n,n),dtype='f')
    def layer():
        background = np.zeros((n,n,3),'f')
        for width in (4,16,48,128):
            noise = rng.normal(0,1,(width,width,3)).astype('f')
            background += rng.uniform(4,45)*sample(noise,x*width/n,y*width/n)
        return np.clip(background+rng.uniform(32,224,3),0,255).astype('f')
    bg,fg = layer(),layer()
    cx,cy = rng.uniform(32,96,2)
    ax,ay = rng.uniform(12,53,2)
    power = rng.choice([2,4,8])
    scale = rng.choice([0.,1.,3.,7.,12.])
    dx,dy,u,v = rng.uniform(-scale,scale,4)
    turn = rng.uniform(-.15,.15)
    wind = rng.uniform(-3,3)
    change = rng.uniform(-35,35)
    for t in (-1,0,1):
        a = sample(bg,x+dx*t,y+dy*t)
        p = x+u*t+turn*t*(y-cy)
        q = y+v*t-turn*t*(x-cx)+wind*t*np.sin(x/24)
        d = ((p-cx)/ax)**power+((q-cy)/ay)**power
        mask = box((d<1).astype('f'),1)[...,None]
        b = sample(fg,p,q)
        rgb = a+mask*(b-a)+change*t
        yield np.rint(np.clip(rgb+rng.normal(0,2,rgb.shape),0,255)).astype('uint8')


def silhouettes(rng,n=128):
    """Narrow moving edges and low-contrast backgrounds. No photographs."""
    y,x = np.indices((n,n),dtype='f')
    d = rng.uniform(4,22)
    a = rng.uniform(-.3,.3)
    shade = rng.uniform(0,50)
    base = rng.uniform(30,180,3)
    ink = rng.uniform(40,235,3)
    background = rng.normal(0,1,(n,n,3))*2+base
    for t in (-1,0,1):
        u = x-d*t+a*t*(y-88)
        v = y+a*t*(x-64)
        distance = np.hypot(u-64,(v-96)*.9)-35
        for j in range(4):
            c = np.hypot(u-(36+j*18),np.maximum(20+3*j-v,v-85).clip(0))-7
            distance = np.minimum(distance,c)
        alpha = np.clip(.5-distance/3,0,1)[...,None]
        texture = (shade*np.sin(u/22)+4*np.cos(v/3))[...,None]
        canvas = background*(1-alpha)+alpha*(ink+texture)
        yield np.rint(np.clip(canvas+rng.normal(0,1,canvas.shape),0,255)).astype('uint8')


def train(count,steps):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    features,images,targets = [],[],[]
    for i in range(count):
        a,c,b = scene(rng) if i<128 else silhouettes(rng)
        f,imageset = candidates(a,b)
        features.append(f)
        images.append(imageset)
        targets.append(c)
    x,colors,y = [torch.from_numpy(np.stack(z)) for z in (features,images,targets)]
    net = torch.nn.Sequential(torch.nn.Linear(10,12),torch.nn.ReLU(),
                              torch.nn.Linear(12,3),torch.nn.Softmax(dim=-1))
    optimizer = torch.optim.Adam(net.parameters(),lr=.012)
    for step in range(steps):
        idx = torch.randint(count,(4,))
        w = net(x[idx]).permute(0,3,1,2)
        w = torch.nn.functional.interpolate(w,scale_factor=8,mode='bilinear',align_corners=False)
        estimate = (colors[idx]*w.permute(0,2,3,1).unsqueeze(3)).sum(-1)
        loss = (estimate-y[idx]).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return [p.detach().flatten().tolist() for p in net.parameters()]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline',action='store_true')
    opts = p.parse_args()
    begin = time.monotonic()
    count,steps = (128,640) if opts.baseline else (192,960)
    values = train(count,steps)
    with opts.out.open('x') as f:
        f.write(json.dumps(values,allow_nan=False)+'\n')
    print(json.dumps(dict(seed=SEED,synthetic_triplets=count,updates=steps,parameters=sum(map(len,values)),
                          numpy=np.__version__,torch=torch.__version__,seconds=time.monotonic()-begin)))
