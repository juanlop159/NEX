"""Decode selected eyelid intervals from an inspected counterpose, reusing every other PNG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from articulation import interpolate
from depth_keys import load_key,publish,rss
from depth_take import Memory,compose,foreground,framing,matte,rgb8
from eyepose import read
from motion import encode_movie
from parallax import plan,smooth
from render import HERE,WEIGHTS,digest,vector
from train_latent import sequence
from worker import require


def timing(nex,count,fps,peaks):
    rate = np.zeros(count)
    for peak in peaks:
        require(4<=peak<count-6 and fps>=12,'peak outside shot or frame rate too low')
        raw = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'eyelids.nex'),
              str(count),str(fps),str(peak)],env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
        rate += vector(raw.strip(),count)
    require(rate.min()>=0 and rate.max()<=1,'overlapping eyelid intervals')
    return rate


class Lids(Memory):
    """Move the leading edge of the lid in reprojected half-resolution TAESD features."""
    amount = 0
    def mix(self,field):
        result = super().mix(field)
        if self.amount==0:
            return result
        y,x = np.indices(field.shape[:2],dtype='f')
        flow = self.current[0]
        delta = 4*interpolate(flow,(x+.5)/4-.5,(y+.5)/4-.5)
        u,v = 2*(x+delta[...,0])+1,2*(y+delta[...,1])+1
        p = float(self.amount)
        for cx,cy,rx,ry in self.eyes:
            dx,dy = (u-cx)/rx,(v-cy)/ry
            span = np.maximum(0,1-(dx/.89)**2)
            travel = (1-p)*1.24*span
            edge = .60-travel
            # Reveal the counterpose progressively from above. As the
            # eyelashes descend, retain the visible iris below the lid.
            weight = smooth((1.45-dx*dx-.76*dy*dy)/.75)
            weight *= smooth((edge+.24-dy+.76*smooth((p-.64)/.34))/.32)*smooth(p/.26)
            eyelid = interpolate(self.closed,(u-1)/2,(v+ry*travel*smooth((dy+1.22)/1.0)-1)/2)
            result += weight[...,None]*(eyelid-result)
        return result


def engine(weights,backend):
    path = weights/'taesd_decoder.safetensors'
    require(digest(path)==WEIGHTS['taesd_decoder'],'decoder changed')
    mem = Lids(0,backend=='metal')
    if backend=='metal':
        import mlx.core as mx
        from sd15_mlx import Decoder
        require(mx.metal.is_available(),'Metal unavailable')
        mx.set_cache_limit(256<<20)
        model = mem.adapt(Decoder)(path)
        def decode(z):
            return np.asarray(model(mx.array(z[None]))[0]).astype('f')
    else:
        import torch
        from sd15_torch import Decoder
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model = mem.adapt(Decoder)(path,backend)
        def decode(z):
            return model(torch.from_numpy(z[None]).to(backend))[0].cpu().numpy()
    return decode,mem


def make(a):
    begin = time.monotonic()
    keys = json.loads((a.keys/'keys.json').read_bytes())
    seq = sequence(a.keys,a.nex)
    base = json.loads((a.take/'receipt.json').read_bytes())
    pose = json.loads((a.pose/'pose.json').read_bytes())
    spec = read(a.spec)
    shot = base['job']
    require(base['keys_sha256']==pose['keys_sha256']==digest(a.keys/'keys.json')
            and pose['job']==spec and pose['source_sha256']==digest(HERE/'eyepose.py')
            and base['version']=='nex-parallax/2' and not base['preview']
            and all(digest(HERE/k)==v for k,v in base['source_sha256'].items())
            and shot==dict(seq.spec,object=shot['object'],guide=shot['guide'])
            and shot['guide']>0,'wrong inputs')
    ticks = plan(a.nex,shot)
    rate = timing(a.nex,len(ticks),shot['fps'],spec['peaks'])
    closed = load_key(a.pose,dict(file='closed.f32',sha256=pose['sha256']))[0]
    top = framing(seq)
    require(len(ticks)==len(base['frames']) and base['crop']==[32,top,448,448],'wrong timeline')
    backend = keys['identity']['backend']
    decode,mem = engine(a.weights,backend)
    prop = decode(load_key(a.keys,keys['records'][0])[0])
    layer = matte(np.clip(prop,0,1),shot)
    mem.anchor = None
    decode(closed)
    mem.closed,mem.anchor = mem.anchor,None
    decode(seq.anchor)
    mem.weight,mem.eyes = shot['guide'],spec['eyes']
    a.out.mkdir(parents=True,exist_ok=False)
    log = []
    for k,row in enumerate(base['frames']):
        file = f'frame_{k:03d}.png'
        src,dest = a.take/file,a.out/file
        require(digest(src)==row['sha256'] and row['tick']==k and row['plan']==ticks[k],'changed source')
        if rate[k]==0:
            shutil.copyfile(src,dest)
        else:
            z = seq.latent(k,a.nex)
            require(hashlib.sha256(z.astype('<f4').tobytes()).hexdigest()==row['latent'],'latent changed')
            mem.current,mem.amount = seq.maps[k],rate[k]
            plate = np.clip(decode(z),0,1)[top:top+448,32:-32]
            rgba = foreground(layer,shot,ticks[k],top)
            Image.fromarray(rgb8(compose(plate,rgba))).save(dest,compress_level=2)
        log.append(dict(tick=k,amount=float(rate[k]),file=file,sha256=digest(dest)))
    encode_movie(a.nex,a.out,shot['fps'],len(log))
    publish(a.out/'blink.json',dict(frames=log,pose_sha256=digest(a.pose/'pose.json'),
           take_sha256=digest(a.take/'receipt.json'),movie_sha256=digest(a.out/'motion.avi'),
           changed_passes=int(np.count_nonzero(rate)),source={k:digest(HERE/k) for k in ('blink.py','eyelids.nex')},
           elapsed_s=time.monotonic()-begin,rss_bytes=rss()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('keys','weights','take','nex','pose','spec','out'):
        p.add_argument('--'+k,type=Path,required=True)
    os.environ['NEX_NO_UPDATE']='1'
    make(p.parse_args())
