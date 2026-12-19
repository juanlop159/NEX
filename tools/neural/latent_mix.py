"""Predict four-channel residuals before decoding, never interpolate RGB."""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from flow import sample
from layers import cubic
from parallax import alignment
from render import HERE,vector
from worker import require


def candidates(seq,tick,left,right):
    require(left<tick<right,'expected a strict in-between')
    t = (tick-left)/(right-left)
    field,head,_ = seq.maps[tick]
    y,x = np.indices((64,64),dtype='f')
    def source(k):
        u,v = alignment(seq.clock[k],field,seq.spec)
        z = seq.residuals[k]
        flow = np.stack((u-x,v-y),-1)
        return z,sample(z,u,v),cubic(z,flow),np.hypot(u-x,v-y)
    a,b,c,d = source(left)
    p,q,r,s = source(right)
    aligned = (1-t)*b+t*q
    direct = (1-t)*a+t*p
    sharp = (1-t)*c+t*r
    # Compensate for two resamplings only in the third hypothesis.
    sharp += .8*(sharp-aligned)
    def mag(z):
        return np.abs(z).mean(-1)*12
    features = np.stack((mag(a-p),mag(b-q),mag(aligned),mag(direct),mag(direct-aligned),
                         mag(sharp-aligned),d+s,np.minimum(d,s),head[:,:,0],
                         np.full_like(x,4*t*(1-t))),-1)
    tiles = features.reshape(32,2,32,2,10).mean((1,3)).clip(0,12)
    return tiles,np.stack((aligned,direct,sharp),-2)


def predict(nex,features):
    n,m,c = features.shape
    require(c==10 and 1<=n*m<=6144 and np.isfinite(features).all()
            and features.min()>=0 and features.max()<=12,'invalid mixture input')
    with tempfile.TemporaryDirectory(prefix='nex-latent-') as tmp:
        (Path(tmp)/'fusion.json').write_bytes((HERE/'latent_mix.json').read_bytes())
        features.astype('<f4').tofile(Path(tmp)/'features.f32')
        data = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'fusion.nex'),str(n*m)],
                                       cwd=tmp,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=45)
    w = vector(data.strip(),n*m*3).reshape(n,m,3)
    require(w.min()>=0 and w.max()<=1 and np.max(abs(w.sum(-1)-1))<1e-6,'invalid mixture output')
    return w.astype('f')


def mixture(w,options):
    return (w.repeat(2,axis=0).repeat(2,axis=1)[...,None]*options).sum(-2)
