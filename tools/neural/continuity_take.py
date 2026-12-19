"""One calibrated actor across generated scene cuts, with independent air and optical controls."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from attention import score
from depth_keys import load_key, publish, rss
from depth_take import rgb8
from motion import encode_movie
from parallax import numbers
from portrait_cast import anchor, manifest
from portrait_take import activate, decoder, signature
from recast import move, scene, sources
from render import HERE, WEIGHTS, digest
from weather import binding, blow, illuminate, strands
from worker import require


def provenance(a):
    files = ['breeze.nex','continuity_take.py','weather.py']
    return {**signature(a),**sources(a.backend),**{f:digest(HERE/f) for f in files}}


def render(a):
    start = time.monotonic()
    orig,style,spec = (manifest(path) for path in (a.rig,a.style,a.score))
    require(numbers([a.wind,*a.light],[(-1,1),(-1,1),(-.7,.7)]), 'wind or light direction')
    require(not a.wind or style['locks'], 'no hair guides')
    source = provenance(a)
    binary = digest(a.nex)
    rows = score(a.nex,spec)
    n,fps = len(rows),spec['fps']
    ticks = list(range(n)) if a.preview is None else sorted(set(a.preview))
    require(ticks and ticks[0]>=0 and ticks[-1]<n, 'bad preview')
    require(bool(a.pose)==bool(spec['blinks']), 'closed pose for blink samples only')
    require(not a.out.exists() and not a.out.is_symlink(), 'fresh output directory required')
    subject,parent,job,origin = anchor(a.actor)
    require(orig['job']==job, 'unrelated actor')
    shift = [0,0]
    scene_hash = None
    target = subject
    if a.scene:
        scene_hash = digest(a.scene/'scene.json')
        target,mask,shift = scene(a.scene,a.nex,parent,subject)
    rig = binding(orig,style,shift)
    closed = None
    pose_hash = None
    if a.pose:
        pose_hash = digest(a.pose/'pose.json')
        doc = manifest(a.pose/'pose.json')
        require(doc['keys_sha256']==parent, 'unrelated closed pose')
        lids = load_key(a.pose,dict(file='closed.f32',sha256=doc['sha256']))[0]
        if a.scene:
            change = move(lids-subject,shift)
            require(not np.any(change[mask[...,0]<1]), 'eyelids outside locked face')
            closed = np.where(change!=0,move(lids,shift),target)
        else:
            closed = lids
    # Reject an outline that does not actually protect both eyes and mouth.
    if a.scene:
        for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
            for u in [x-r,x,x+r]:
                require(mask[int(y//8),int(u//8),0]==1, 'landmark outside locked face')
    wind = strands(a.nex,n,fps,a.wind,style,rig,shift)
    prepare,decode = decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    field = prepare(target)
    lids = prepare(closed) if closed is not None else None
    a.out.mkdir(parents=True,exist_ok=False)
    frames = []
    for k in ticks:
        dx = wind(k)
        row = rows[k]
        live = activate(rig,row,spec['still'],False,blow(field,dx),lids)
        image = decode(live)
        if not a.dry:
            image = illuminate(image,rig,style,shift,row,a.light,spec['still'])
        png = a.out/f'frame_{k:03d}.png'
        Image.fromarray(rgb8(image)).save(png,compress_level=2)
        frames.append(dict(tick=k,sha256=digest(png),controls=row.tolist(),
                           air_px=[float(dx.min()),float(dx.max())]))
        if k%40==0:
            print('tick',k,'elapsed',round(time.monotonic()-start,2),flush=True)
    avi = None
    if a.preview is None:
        require(frames[0]['sha256']==frames[-1]['sha256'], 'endpoint drift')
        encode_movie(a.nex,a.out,fps,n)
        avi = digest(a.out/'motion.avi')
    require(source==provenance(a) and binary==digest(a.nex) and orig==manifest(a.rig) and
            style==manifest(a.style) and spec==manifest(a.score), 'inputs changed')
    inputs = dict(actor=parent,scene=scene_hash,pose=pose_hash,origin=origin,backend=a.backend,
                  decoder=WEIGHTS['taesd_decoder'],nex=binary,source=source,score=spec,rig=orig,
                  style=style,shift=shift,wind=a.wind,light=a.light,dry=a.dry)
    result = dict(version='nex-cut/1',inputs=inputs,preview=a.preview is not None,frames=frames,
                  movie_sha256=avi,rss_bytes=rss(),elapsed_s=time.monotonic()-start)
    publish(a.out/'take.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frames','inputs')}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','actor','rig','style','score','out','pose','scene'):
        p.add_argument('--'+key,type=Path,required=key not in ('pose','scene'))
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    p.add_argument('--wind',type=float,default=0.)
    p.add_argument('--light',nargs=2,type=float,default=[-.56,-.38])
    p.add_argument('--dry',action='store_true',help='omit the optical pass for a paired control')
    p.add_argument('--preview',nargs='+',type=int)
    require(__debug__, 'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    render(p.parse_args())
