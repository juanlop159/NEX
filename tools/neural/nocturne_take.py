"""Decode a repeatable night portrait, or inspect its NEX timeline without weights."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from attention import score
from continuity_take import provenance
from depth_keys import load_key, publish, rss
from depth_take import rgb8
from motion import encode_movie
from nocturne import Head, corneas, light_frame, lighting
from parallax import numbers
from portrait_cast import anchor, manifest
from portrait_take import decoder
from recast import move, scene
from render import HERE, WEIGHTS, digest
from weather import binding, blow, strands
from worker import require


def signature(a):
    files = ('nocturne_take.py','nocturne.py','nocturne.nex')
    return {**provenance(a),**{f:digest(HERE/f) for f in files}}


def anchors(a,orig,style):
    subject,parent,job,origin = anchor(a.actor)
    require(orig['job']==job,'unrelated actor')
    shift = [0,0]
    target = subject
    if a.scene:
        target,mask,shift = scene(a.scene,a.nex,parent,subject)
    rig = binding(orig,style,shift)
    if a.scene:
        for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
            for u in [x-r,x,x+r]:
                require(mask[int(y//8),int(u//8),0]==1,'landmark outside locked face')
    closed = None
    if a.pose:
        doc = manifest(a.pose/'pose.json')
        require(doc['keys_sha256']==parent,'unrelated closed pose')
        closed = load_key(a.pose,dict(file='closed.f32',sha256=doc['sha256']))[0]
        if a.scene:
            change = move(closed-subject,shift)
            require(not np.any(change[mask[...,0]<1]),'eyelids outside locked face')
            closed = np.where(change!=0,move(closed,shift),target)
    return target,closed,rig,shift,parent,origin


def render(a):
    start = time.monotonic()
    orig,style,spec = (manifest(path) for path in (a.rig,a.style,a.score))
    require(numbers([a.wind,a.turn],[(-1,1),(0,2.5)]),'wind or turn out of bounds')
    binding(orig,style,[0,0])
    require(not a.wind or style['locks'],'no hair guides')
    binary = digest(a.nex)
    rows = score(a.nex,spec)
    n,fps = len(rows),spec['fps']
    signals = lighting(a.nex,rows,fps,a.side,a.turn)
    ticks = list(range(n)) if a.preview is None else sorted(set(a.preview))
    require(ticks and ticks[0]>=0 and ticks[-1]<n,'bad preview')
    print(json.dumps(dict(frames=len(ticks),fps=fps,seed=orig['job']['seed'],
                          turn_control=[signals[:,4].min().item(),signals[:,4].max().item()],
                          extra_unet=0,render=a.render)),flush=True)
    if not a.render:
        return
    require(a.actor and a.out and a.backend and a.weights,'missing render arguments')
    require(bool(a.pose)==bool(spec['blinks']),'closed pose for blink samples only')
    require(not a.out.exists() and not a.out.is_symlink(),'fresh output directory required')
    def records():
        return [digest(path/file) if path else None for path,file in
                ((a.scene,'scene.json'),(a.pose,'pose.json'),(a.actor,'keys.json' if (a.actor/'keys.json').exists() else 'actor.json'))]
    hashes = records()
    source = signature(a)
    target,closed,rig,shift,parent,origin = anchors(a,orig,style)
    head = Head(rig)
    wind = strands(a.nex,n,fps,a.wind,style,rig,shift)
    prepare,decode = decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    field = prepare(target)
    lids = prepare(closed) if closed is not None else None
    a.out.mkdir(parents=True,exist_ok=False)
    frames = []
    for k in ticks:
        dx = wind(k)
        row,signal = rows[k],signals[k]
        uv,normal,step = head.project(signal[4])
        live = head.features(uv,row,blow(field,dx),lids)
        image = decode(live)
        optics = []
        if a.mode!='day':
            linear = light_frame(image,head,uv,normal,signal)
            if a.mode=='night':
                optics = corneas(linear,uv,rig,style,shift,row,signal)
            image = np.maximum(linear,0)**(1/2.2)
        png = a.out/f'frame_{k:03d}.png'
        Image.fromarray(rgb8(image)).save(png,compress_level=2)
        frames.append(dict(tick=k,sha256=digest(png),controls=row.tolist(),signal=signal.tolist(),
                           min_step=step,reflections=optics,air_px=[float(dx.min()),float(dx.max())]))
        if k%40==0:
            print('tick',k,'elapsed',round(time.monotonic()-start,2),flush=True)
    avi = None
    if a.preview is None:
        require(frames[0]['sha256']==frames[-1]['sha256'],'endpoint drift')
        encode_movie(a.nex,a.out,fps,n)
        avi = digest(a.out/'motion.avi')
    require(source==signature(a) and binary==digest(a.nex) and orig==manifest(a.rig)
            and style==manifest(a.style) and spec==manifest(a.score) and hashes==records(),
            'inputs changed')
    inputs = dict(actor=parent,scene=hashes[0],pose=hashes[1],origin=origin,backend=a.backend,
                  decoder=WEIGHTS['taesd_decoder'],nex=binary,source=source,score=spec,rig=orig,
                  style=style,shift=shift,wind=a.wind,turn=a.turn,side=a.side,mode=a.mode)
    result = dict(version='nex-nocturne/1',inputs=inputs,preview=a.preview is not None,frames=frames,
                  movie_sha256=avi,rss_bytes=rss(),elapsed_s=time.monotonic()-start)
    publish(a.out/'take.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frames','inputs')}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','actor','rig','style','score','out','pose','scene'):
        p.add_argument('--'+key,type=Path,required=key=='nex')
    p.set_defaults(rig=HERE/'portraits/sol-rig.json',style=HERE/'portraits/sol-style.json',
                   score=HERE/'performances/passage.json')
    p.add_argument('--backend',choices=['metal','cpu','cuda'])
    p.add_argument('--wind',type=float,default=0.)
    p.add_argument('--turn',type=float,default=2.5,help='head rotation gain (0 to 2.5)')
    p.add_argument('--side',type=int,choices=(-1,1),default=1)
    p.add_argument('--mode',choices=('night','diffuse','day'),default='night')
    p.add_argument('--preview',nargs='+',type=int)
    p.add_argument('--render',action='store_true')
    require(__debug__,'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    render(p.parse_args())
