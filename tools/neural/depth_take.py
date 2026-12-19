"""Decode every pose in a checkpointed depth shot. Keep foreground occlusion separate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image,__version__ as pillow

from articulation import FeatureGuide,interpolate
from depth_keys import lineage,load_key,publish,rss,validate_prefix
from flow import box,sample
from latent_mix import candidates,mixture,predict
from layers import cubic
from motion import encode_movie
from parallax import inverse,plan,smooth,validate
from render import HERE,WEIGHTS,digest
from worker import require


class Memory(FeatureGuide):
    """Reproject clean layer-17 features into each absolute camera view."""
    def mix(self,field):
        if self.anchor is None:
            self.anchor = field.copy()
            return field
        flow,head,_ = self.current
        y,x = np.indices(field.shape[:2],dtype='f')
        u,v = (x+.5)/4-.5,(y+.5)/4-.5
        delta = 4*interpolate(flow,u,v)
        memory = interpolate(self.anchor,x+delta[:,:,0],y+delta[:,:,1])
        k = self.weight*(.38+.62*interpolate(head,u,v))
        return field+k*(memory-field)


def decoder(path,backend):
    metal = backend=='metal'
    memory = Memory(0,metal)
    if metal:
        import mlx.core as mx
        from sd15_mlx import Decoder
        require(mx.metal.is_available(),'Metal unavailable')
        mx.set_cache_limit(256<<20)
        model = memory.adapt(Decoder)(path)
        def decode(x):
            return np.asarray(model(mx.array(x[None]))[0]).astype('f')
    else:
        import torch
        from sd15_torch import Decoder
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model = memory.adapt(Decoder)(path,backend)
        def decode(x):
            return model(torch.from_numpy(x[None]).to(backend))[0].cpu().numpy()
    return decode,memory


class Sequence:
    def __init__(self,spec,clock,keys):
        self.anchor = keys[0]
        self.keys = keys
        self.spec,self.clock = spec,clock
        self.maps = [inverse(row,spec) for row in clock]
        self.residuals = {k:z-cubic(self.anchor,self.maps[k][0]) for k,z in keys.items()}

    def latent(self,tick,nex):
        if tick in self.keys:
            return self.keys[tick]
        step = self.spec['stride']
        start = tick//step*step
        features,options = candidates(self,tick,start,start+step)
        residual = mixture(predict(nex,features),options)
        return cubic(self.anchor,self.maps[tick][0])+residual


def rgb8(x):
    require(np.isfinite(x).all(),'nonfinite pixels')
    return np.rint(np.clip(x,0,1)*255).astype('uint8')


def matte(rgb,spec):
    # Explicit black-background asset contract. Mask failure must remain visible.
    y,x = np.indices(rgb.shape[:2],dtype='f')
    a = smooth((rgb.max(axis=2)-.060)/.23)
    edge = np.minimum(x,511-x)
    a *= smooth(edge/32)*smooth(y/32)
    a *= smooth((511-y)/36)
    require(.015<float(a.mean())<.94,'foreground matte requires an isolated subject')
    rgba = np.concatenate([rgb*rgb*a[...,None],a[...,None]],axis=-1)
    r = round(spec['object'][5]*512/spec['object'][3])
    # Convolution spreads colour beyond the original image boundary. Keep
    # one fully transparent texel outside its full three-pass support so
    # clamped texture addressing never stretches the bokeh into stripes.
    margin = 3*r+1
    rgba = np.pad(rgba,((margin,margin),(margin,margin),(0,0)))
    if r:
        for _ in range(3):
            rgba = box(rgba,r)
    return rgba


def foreground(layer,spec,r,top=32):
    # The stem bends more at its free end. The root only follows the camera.
    y,x = np.indices((448,448),dtype='f')+.5-224
    _,_,y0,size,_,_ = spec['object']
    scale = r['near_scale']
    dx,dy = x-r['near_x'],y+top-32-y0*scale
    arm = size*scale
    t = np.deg2rad(r['wind'])*smooth(.50-dy/arm)
    u = (dx*np.cos(t)+(dy-arm*.5)*np.sin(t))/arm+.5
    v = ((dy-arm*.5)*np.cos(t)-dx*np.sin(t))/arm+1
    offset = (len(layer)-512)//2-.5
    return sample(layer,u*512+offset,v*512+offset)


def framing(seq):
    # Keep a high face in the gate as the camera advances. The top is
    # fixed for the full shot. Check every newly exposed latent cell.
    top = min(32,max(8,8*round((seq.spec['face'][1]-176)/8)))
    y,x = np.indices((64,64),dtype='f')*8+4
    if top<32:
        gate = np.s_[top//8:4,4:-4]
        for flow,_,_ in seq.maps:
            edges = np.stack((x[gate],y[gate]),-1)+8*flow[gate]
            require(edges.min()>=4 and edges.max()<=508,'high framing exceeds projection')
    return top


def compose(base,rgba):
    return np.sqrt(np.maximum(0,base**2*(1-rgba[...,3:])+rgba[...,:3]))


def generate(args):
    begin = time.monotonic()
    state = args.keys/'keys.json'
    require(state.stat().st_size<=2**20,'oversized checkpoint')
    state_hash = digest(state)
    data = json.loads(state.read_bytes())
    identity = data['identity']
    original = identity['job']
    clock = plan(args.nex,original)
    signature = lineage(original,args.nex,identity['backend'],identity['tokenization'],clock)
    validate_prefix(args.keys,data,signature,complete=True)
    spec = dict(original)
    if args.stage is not None:
        require(args.stage.stat().st_size<=2048,'oversized override')
        edits = json.loads(args.stage.read_bytes())
        require(type(edits) is dict and not set(edits)-{'object','guide'},'only foreground or memory may change')
        spec.update(edits)
        validate(spec)
        clock = plan(args.nex,spec)
    path = args.weights/'taesd_decoder.safetensors'
    require(digest(path)==WEIGHTS['taesd_decoder'],'bad decoder hash')
    sources = ['depth_take.py','latent_mix.py','latent_mix.json','fusion.nex','flow.py','motion.py','articulation.py']
    before = {s:digest(HERE/s) for s in sources}
    keys = {rec['tick']:load_key(args.keys,rec)[0] for rec in data['records'][1:]}
    seq = Sequence(spec,clock,keys)
    top = framing(seq)
    selection = list(range(len(clock)))
    if args.preview:
        selection = sorted(set(args.preview))
        require(0<=selection[0] and selection[-1]<len(clock),'invalid preview ticks')
    args.out.mkdir(parents=True,exist_ok=False)
    decode,memory = decoder(path,identity['backend'])
    prop = np.clip(decode(load_key(args.keys,data['records'][0])[0]),0,1)
    Image.fromarray(rgb8(prop)).save(args.out/'prop.png')
    layer = matte(prop,spec)
    memory.anchor = None
    base = np.clip(decode(keys[0]),0,1)
    Image.fromarray(rgb8(base)).save(args.out/'subject.png')
    memory.weight = spec['guide']
    records = []
    if args.plates:
        (args.out/'clean').mkdir()
        (args.out/'opacity').mkdir()
    for tick in selection:
        t0 = time.monotonic()
        memory.current = seq.maps[tick]
        z = seq.latent(tick,args.nex)
        plate = (base if tick==0 else np.clip(decode(z),0,1))[top:top+448,32:-32]
        rgba = foreground(layer,spec,clock[tick],top)
        result = rgb8(compose(plate,rgba))
        name = f'frame_{tick:03d}.png'
        dst = args.out/name
        Image.fromarray(result).save(dst,compress_level=2)
        if args.plates:
            Image.fromarray(rgb8(plate)).save(args.out/'clean'/name,compress_level=2)
            Image.fromarray(rgb8(rgba[:,:,3])).save(args.out/'opacity'/name,compress_level=2)
        records.append(dict(tick=tick,file=name,key=tick in keys,sha256=digest(dst),
                       latent=hashlib.sha256(z.astype('<f4').tobytes()).hexdigest(),
                       clean=hashlib.sha256(rgb8(plate).tobytes()).hexdigest(),
                       opacity=hashlib.sha256(rgb8(rgba[:,:,3]).tobytes()).hexdigest(),
                       coverage=float(rgba[:,:,3].mean()),plan=clock[tick],
                       projection=seq.maps[tick][2],seconds=time.monotonic()-t0))
        if tick%16==0:
            print('decoded',tick,'of',len(clock)-1,flush=True)
    movie = None
    if not args.preview:
        encode_movie(args.nex,args.out,spec['fps'],len(records))
        movie = digest(args.out/'motion.avi')
    require(state_hash==digest(state) and before=={s:digest(HERE/s) for s in sources}
            and lineage(original,args.nex,identity['backend'],identity['tokenization'],plan(args.nex,original))==signature,
            'inputs changed during decode')
    receipt = dict(version='nex-parallax/2',crop=[32,top,448,448],preview=bool(args.preview),job=spec,keys_sha256=state_hash,
                   source_sha256=before,frames=records,movie_sha256=movie,
                   subject_sha256=digest(args.out/'subject.png'),prop_sha256=digest(args.out/'prop.png'),
                   decoder_calls=len(selection)+1+int(0 not in selection),unet_calls=0,
                   elapsed_s=time.monotonic()-begin,rss_bytes=rss(),pillow=pillow)
    if identity['backend']=='metal':
        import mlx.core as mx
        receipt['mlx_peak_bytes'] = mx.get_peak_memory()
    publish(args.out/'receipt.json',receipt)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','keys','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--preview',nargs='+',type=int)
    p.add_argument('--stage',type=Path)
    p.add_argument('--plates',action='store_true')
    opts = p.parse_args()
    if not __debug__ or opts.out.exists():
        p.error('enable assertions, use a fresh output directory')
    os.environ['NEX_NO_UPDATE']='1'
    generate(opts)
