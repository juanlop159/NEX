"""Decode an independent pose at each tick, directly from two neural feature anchors."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from articulation import FeatureGuide,interpolate
from attention import coordinates,lens,score,validate
from depth_keys import load_key,publish,rss
from depth_take import rgb8
from motion import encode_movie
from parallax import inverse
from portrait_cast import anchor,manifest
from render import HERE,WEIGHTS,digest
from worker import require


class Capture(FeatureGuide):
    def mix(self,field):
        self.field = field.copy()
        return field


def decoder(path,backend,*,split=False):
    """Cache up to TAESD layer 17. Re-run the final learned residual block per tick."""
    require(digest(path)==WEIGHTS['taesd_decoder'],'wrong TAESD decoder')
    cap = Capture(0,backend=='metal')
    if backend=='metal':
        import mlx.core as mx
        from sd15_mlx import Decoder,up
        require(mx.metal.is_available(),'Metal unavailable')
        mx.set_cache_limit(256<<20)
        model = cap.adapt(Decoder)(path)
        def full(z):
            return np.asarray(model(mx.array(z[None]))[0]).astype('f')
        def tensor(field):
            return mx.array(field[None])
        def start(field):
            return up(tensor(field))
        def relu(x):
            return mx.maximum(0,x)
        def end(x):
            return np.asarray(x[0]).astype('f')
    else:
        import torch
        from sd15_torch import Decoder
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model = cap.adapt(Decoder)(path,backend)
        def full(z):
            return model(torch.from_numpy(z[None]).to(backend))[0].cpu().numpy()
        def tensor(field):
            return torch.from_numpy(field).to(backend).permute(2,0,1)[None]
        def start(field):
            t = tensor(field)
            return torch.nn.functional.interpolate(t,scale_factor=2)
        def relu(x):
            return x.relu()
        def end(x):
            return x[0].permute(1,2,0).cpu().numpy()
    def residual(field):
        def conv(x,key):
            return Decoder.conv(model,x,key)
        x = conv(start(field),'17')
        h = relu(conv(x,'18.conv.0'))
        h = relu(conv(h,'18.conv.2'))
        return relu(x+conv(h,'18.conv.4'))
    def tail(field):
        return end(Decoder.conv(model,residual(field),'19'))
    def expand(field):
        return end(residual(field))
    def readout(field):
        return end(Decoder.conv(model,tensor(field),'19'))
    def prepare(z):
        rgb = full(z)
        field = cap.field
        require(np.array_equal(rgb,tail(field)),'cached decoder diverges from full TAESD')
        return field
    if split:
        return prepare,expand,readout
    return prepare,tail


def activate(rig,row,still,mouth_only,neutral,closed):
    y,x = np.indices((256,256),dtype='f')*2+1
    if not still and any(row[[4,7,9]]):
        spec,view = lens(rig,row)
        view['time']=0
        flow,_,_ = inverse(view,spec)
        delta = interpolate(flow,x/8-.5,y/8-.5)*8
        x,y = x+delta[...,0],y+delta[...,1]
    X,Y,u,v,amount = coordinates(x,y,rig,row,mouth_only)
    def sample(f,a,b):
        return interpolate(f,(a-1)/2,(b-1)/2)
    out = sample(neutral,X,Y)
    if row[8]:
        require(closed is not None,'missing lid pose')
        inside = amount>0
        target = sample(closed,u[inside],v[inside])
        out[inside] += amount[inside,None]*(target-out[inside])
    return out


def signature(a):
    sources = ['attention.nex','attention.py','portrait_take.py','portrait_cast.py','motion.py',
               'parallax.py','articulation.py','sd15_mlx.py' if a.backend=='metal' else 'sd15_torch.py']
    return {name:digest(HERE/name) for name in sources}


def render(a):
    begin = time.monotonic()
    spec,rig = manifest(a.score),manifest(a.rig)
    validate(rig)
    rows = score(a.nex,spec)
    require(not a.mouth_only or (spec['still'] and not spec['blinks']),'use a fixed unoccluded control')
    count = len(rows)
    summary = dict(frames=count,fps=spec['fps'],seconds=(count-1)/spec['fps'],
                   blinks=spec['blinks'],seed=rig['job']['seed'],extra_unet=0)
    print(json.dumps(summary),flush=True)
    if not a.render:
        return
    require(a.actor and a.weights and a.backend and a.out,'render needs actor, weights, backend and out')
    require(bool(a.pose)==bool(spec['blinks']),'supply one inspected closed pose only for blink scores')
    z,root,job,origin = anchor(a.actor)
    require(job==rig['job'],'calibration belongs to another subject')
    closed = None
    pose_hash = None
    if a.pose:
        pose_hash = digest(a.pose/'pose.json')
        rec = manifest(a.pose/'pose.json')
        require(rec['keys_sha256']==root,'closed pose belongs to another generation')
        closed = load_key(a.pose,dict(file='closed.f32',sha256=rec['sha256']))[0]
    inputs = dict(actor=root,job=job,origin=origin,closed=pose_hash,nex=digest(a.nex),
                  backend=a.backend,decoder=WEIGHTS['taesd_decoder'],source=signature(a),
                  rig=rig,score=spec,mouth_only=a.mouth_only)
    preview = a.preview is not None
    ticks = sorted(set(a.preview)) if preview else list(range(count))
    require(ticks and ticks[0]>=0 and ticks[-1]<count,'preview tick')
    require(not a.out.exists() and not a.out.is_symlink(),'new output directory required')
    prepare,decode = decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    neutral = prepare(z)
    lids = prepare(closed) if closed is not None else None
    a.out.mkdir(parents=True,exist_ok=False)
    frames = []
    for k in ticks:
        row = rows[k]
        field = activate(rig,row,spec['still'],a.mouth_only,neutral,lids)
        rgb = rgb8(decode(field))
        file = a.out/f'frame_{k:03d}.png'
        Image.fromarray(rgb).save(file,compress_level=2)
        frames.append(dict(tick=k,file=file.name,sha256=digest(file),controls=row.tolist()))
        if k%40==0:
            print('tick',k,'elapsed',round(time.monotonic()-begin,2),flush=True)
    movie = None
    if not preview:
        require(frames[0]['sha256']==frames[-1]['sha256'],'neutral endpoint drift')
        encode_movie(a.nex,a.out,spec['fps'],len(frames))
        movie = digest(a.out/'motion.avi')
    require(inputs['source']==signature(a) and inputs['nex']==digest(a.nex)
            and rig==manifest(a.rig) and spec==manifest(a.score),'sources changed')
    result = dict(version='nex-attention/1',inputs=inputs,preview=preview,frames=frames,
                  movie_sha256=movie,rss_bytes=rss(),elapsed_s=time.monotonic()-begin)
    publish(a.out/'take.json',result)
    print('elapsed',result['elapsed_s'],'rss',result['rss_bytes'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','actor','rig','score','weights','pose','out'):
        p.add_argument('--'+key,type=Path,required=key in ('nex','rig','score'))
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    p.add_argument('--render',action='store_true')
    p.add_argument('--mouth-only',action='store_true')
    p.add_argument('--preview',nargs='+',type=int)
    if not __debug__:
        p.error('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    render(p.parse_args())
