"""Decode a bounded gesture over a verified parallax or stabilized NEX take."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from depth_keys import load_key,publish,rss
from depth_take import decoder,framing,rgb8
from expression import Performance,specification
from expression_keys import check,signature
from flow import sample
from layers import cubic
from motion import encode_movie
from parallax import plan,smooth
from render import HERE,WEIGHTS,digest
from steady import image,read_plate,u8
from train_latent import sequence
from worker import require


def bounded(path):
    require(path.stat().st_size<=2**20 and not path.is_symlink(),'unexpected manifest')
    return json.loads(path.read_bytes())


def support(perf,k,top):
    # Keep expression edits below the eyes and away from the chin.
    y,x = np.indices((448,448),dtype='f')
    u,v = x+32.5,y+top+.5
    shift = sample(perf.seq.maps[k][0],u/8-.5,v/8-.5)*8
    cx,cy,r = perf.spec['lips']
    dx,dy = (u+shift[...,0]-cx)/r,(v+shift[...,1]-cy)/r
    return smooth((2-abs(dx))/.48)*smooth((dy+1.25)/.72)*smooth((1.24-dy)/.6)


def corrected(base,neutral,posed,opacity,mask):
    # The original branch is already in the composite. Apply the signed
    # change in squared colour only through the unoccluded proportion.
    f = mask*(1-opacity.astype('f')/255)
    diff = (posed.astype('f')**2-neutral.astype('f')**2)*f[...,None]
    return u8(np.sqrt(np.maximum(0,base.astype('f')**2+diff)))


def residuals(perf,folder,data):
    result = {}
    for row in data['frames']:
        k = row['tick']
        z = load_key(folder,row)[0]
        result[k] = z-cubic(perf.seq.anchor,perf.maps[k][0])
    return result


def pose(perf,k,z,updates):
    # Preserve the old residual outside the moving face. Reconstruct each
    # missing tick relative to its own projected anchor, never a previous PNG.
    flow,gate = perf.maps[k]
    original = perf.seq.maps[k][0]
    old = cubic(perf.seq.anchor,original)
    moved = cubic(perf.seq.anchor,flow)
    residue = z-old
    if updates:
        if k in updates:
            correction = updates[k]
        else:
            correction = (updates.get(k-1,residue)+updates.get(k+1,residue))*.5
        residue = residue+gate*(correction-residue)
    result = moved+residue
    return np.where(gate==0,z,result)


def render(args):
    start = time.monotonic()
    src = args.source or args.take
    data = bounded(args.keys/'keys.json')
    backend = data['identity']['backend']
    seq = sequence(args.keys,args.nex)
    expression,_ = specification(args.spec,seq.spec)
    perf = Performance(seq,args.nex,expression)
    proof = signature(args.keys,args.nex,expression)
    base = bounded(args.take/'receipt.json')
    source = bounded(src/'receipt.json')
    shot = base['job']
    top = framing(seq)
    require(base['keys_sha256']==proof['keys'] and base['version']=='nex-parallax/2' and
            not base['preview'] and shot==dict(seq.spec,guide=shot['guide'],object=shot['object']) and
            base['crop']==[32,top,448,448] and shot['guide']>0,'invalid source job')
    if args.source:
        require(source['version']=='nex-steady/1' and source['take_sha256']==digest(args.take/'receipt.json')
                and source['job']==shot and source['crop']==base['crop'],'source not derived from take')
    track = plan(args.nex,shot)
    require(len(base['frames'])==len(track)==len(source['frames']),'invalid frame count')
    sources = ['expression_take.py','motion.py','steady.py','flow.py','articulation.py']
    inputs = [args.keys/'keys.json',args.spec,args.take/'receipt.json',src/'receipt.json']
    updates = {}
    record = None
    if args.poses:
        state = args.poses/'expression.json'
        record = bounded(state)
        check(args.poses,record,proof,perf.keys,True)
        inputs.append(state)
        updates = residuals(perf,args.poses,record)
    hashes = [digest(f) for f in inputs]
    path = args.weights/'taesd_decoder.safetensors'
    require(digest(path)==WEIGHTS['taesd_decoder'],'decoder mismatch')
    decode,memory = decoder(path,backend)
    decode(seq.anchor)
    memory.weight = shot['guide']
    ticks = list(range(len(track)))
    if args.preview:
        ticks = sorted(set(args.preview))
        require(ticks[0]>=0 and ticks[-1]<len(track),'bad preview')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'clean').mkdir()
    log = []
    for k in ticks:
        name = f'frame_{k:03d}.png'
        row = base['frames'][k]
        control = source['frames'][k]
        require(all(r['tick']==k and r['plan']==track[k] and r['file']==name for r in (row,control))
                and digest(src/name)==control['sha256'],'timeline or frame mismatch')
        out = args.out/name
        plate = args.out/'clean'/name
        latent = None
        changed = 0
        if k not in perf.maps:
            read_plate(src,control)
            shutil.copyfile(src/name,out)
            shutil.copyfile(src/'clean'/name,plate)
        else:
            z = seq.latent(k,args.nex)
            require(hashlib.sha256(z.astype('<f4').tobytes()).hexdigest()==row['latent'],'latent changed')
            z = pose(perf,k,z,updates)
            latent = hashlib.sha256(z.astype('<f4').tobytes()).hexdigest()
            flow,_ = perf.maps[k]
            memory.current = (flow,*seq.maps[k][1:])
            posed = rgb8(decode(z))[top:top+448,32:-32]
            m = support(perf,k,top)
            a = image(args.take/'opacity'/name,'L')
            require(hashlib.sha256(a.tobytes()).hexdigest()==row['opacity'],'changed opacity')
            neutral = read_plate(args.take,row)
            original = image(src/name,'RGB')
            clean = read_plate(src,control)
            result = corrected(original,neutral,posed,a,m)
            newclean = corrected(clean,neutral,posed,np.zeros_like(a),m)
            changed = int(np.count_nonzero(np.any(result!=original,-1)))
            require(not np.any(result[(m==0)|(a==255)]!=original[(m==0)|(a==255)]),'escaped support')
            Image.fromarray(result).save(out,compress_level=2)
            Image.fromarray(newclean).save(plate,compress_level=2)
        log.append(dict(tick=k,file=name,latent=latent,activation=perf.controls[k].tolist(),
                        sha256=digest(out),clean_png=digest(plate),changed=changed))
    movie = None
    if not args.preview:
        encode_movie(args.nex,args.out,shot['fps'],len(log))
        movie = digest(args.out/'motion.avi')
    require(hashes==[digest(f) for f in inputs] and signature(args.keys,args.nex,expression)==proof,
            'inputs changed during decode')
    doc = dict(version='nex-gesture/1',job=shot,expression=expression,keys_sha256=hashes[0],
               take_sha256=hashes[2],source_sha256=hashes[3],poses_sha256=hashes[4] if args.poses else None,
               method='diffusion' if updates else 'geometry',preview=bool(args.preview),
               source={f:digest(HERE/f) for f in sources},nex_sha256=proof['nex'],backend=backend,
               frames=log,movie_sha256=movie,rss_bytes=rss(),seconds=time.monotonic()-start,
               decode_calls=1+sum(r['latent'] is not None for r in log),
               min_area=perf.minimum,max_shift_px=perf.peak)
    publish(args.out/'gesture.json',doc)
    print(doc['method'],len(log),doc['seconds'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('nex','weights','keys','spec','take','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--source',type=Path)
    p.add_argument('--preview',nargs='+',type=int)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--poses',type=Path)
    mode.add_argument('--geometry-only',action='store_true')
    os.environ['NEX_NO_UPDATE']='1'
    render(p.parse_args())
