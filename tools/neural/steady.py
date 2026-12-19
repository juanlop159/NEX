"""Bounded three-frame filtering in the moving actor's coordinates. Never recurse."""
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

from depth_keys import publish,rss
from flow import box,sample
from layers import cubic
from motion import encode_movie
from parallax import inverse,plan,relief,smooth
from render import HERE,digest,vector
from worker import require


def table(nex):
    out = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'steady.nex'),'6','36','.65'],
          env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    return vector(out.strip(),256).astype('f')


def coordinates(row,spec,top):
    # Reconstruct the same anchor addresses used by the latent camera.
    flow,head,_ = inverse(row,spec)
    y,x = np.indices((448,448),dtype='f')
    u,v = x+32.5,y+top+.5
    grid = (u/8-.5,v/8-.5)
    shift = 8*sample(flow,*grid)
    return u+shift[...,0],v+shift[...,1],sample(head,*grid)[...,0]


def transport(plate,origin,source,spec,top):
    x,y,mask = origin
    u,v,_,_ = relief(x,y,source,spec)
    u,v = u-32.5,v-top-.5
    valid = (u>=1)&(v>=1)&(u<446)&(v<446)
    j,i = np.indices(u.shape,dtype='f')
    return cubic(plate,np.stack((u-i,v-j),-1)),valid


def consensus(center,a,b,gate,weights):
    # Suppress transient sensor-phase shimmer, reject unmatched expressions.
    mean = (a+b)*.5
    error = np.maximum(abs(a-b).max(-1),abs(center-mean).max(-1))
    diff = box(error,1)
    penalty = np.rint(np.maximum(diff,error*.6)).clip(0,255).astype('uint8')
    support = gate*weights[penalty]
    return (mean-center)*support[...,None]


def image(path,mode):
    with Image.open(path) as src:
        require(src.size==(448,448) and src.mode==mode,'unexpected plate')
        return np.asarray(src)


def read_plate(path,row):
    clean = image(path/'clean'/row['file'],'RGB')
    require(hashlib.sha256(clean.tobytes()).hexdigest()==row['clean'],'clean plate changed')
    return clean.astype('f')


def u8(x):
    return np.rint(x).clip(0,255).astype('uint8')


def render(args):
    start = time.monotonic()
    receipt = args.take/'receipt.json'
    fingerprint = digest(receipt)
    doc = json.loads(receipt.read_bytes())
    require(doc['version']=='nex-parallax/2' and not doc['preview'],'complete parallax plates required')
    spec,rows = doc['job'],doc['frames']
    clock = plan(args.nex,spec)
    top = doc['crop'][1]
    require(doc['crop']==[32,top,448,448] and top in (8,16,24,32) and len(rows)==len(clock),'frame geometry')
    for k,r in enumerate(rows):
        require(r['tick']==k and r['file']==f'frame_{k:03d}.png' and r['plan']==clock[k],'invalid timeline')
    edits = None
    if args.blink:
        edits = json.loads((args.blink/'blink.json').read_bytes())
        require(edits['take_sha256']==fingerprint and len(edits['frames'])==len(rows),'blink mismatch')
    protect = set()
    if edits:
        for k,r in enumerate(edits['frames']):
            require(r['tick']==k and r['file']==rows[k]['file'],'blink timeline')
            if r['amount']!=0:
                protect.update((k-1,k,k+1))
            else:
                require(r['sha256']==rows[k]['sha256'],'unmarked blink')
    weights = table(args.nex)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'clean').mkdir()
    (args.out/'opacity').mkdir()
    history = {}
    log = []
    for k,row in enumerate(rows):
        name = row['file']
        for t in range(max(0,k-1),min(k+2,len(rows))):
            if t not in history:
                history[t] = read_plate(args.take,rows[t])
        history.pop(k-2,None)
        path = (args.blink or args.take)/name
        expected = edits['frames'][k] if edits else row
        require(digest(path)==expected['sha256'],'frame mismatch')
        alpha = image(args.take/'opacity'/name,'L')
        require(hashlib.sha256(alpha.tobytes()).hexdigest()==row['opacity'],'alpha changed')
        shutil.copyfile(args.take/'opacity'/name,args.out/'opacity'/name)
        center = history[k]
        skip = k in protect or k in (0,len(rows)-1)
        if skip:
            clean = u8(center)
            shutil.copyfile(path,args.out/name)
            shutil.copyfile(args.take/'clean'/name,args.out/'clean'/name)
        else:
            origin = coordinates(row['plan'],spec,top)
            a,valid_a = transport(history[k-1],origin,clock[k-1],spec,top)
            b,valid_b = transport(history[k+1],origin,clock[k+1],spec,top)
            gate = smooth(origin[2])*valid_a*valid_b
            delta = consensus(center,a,b,gate,weights)
            clean = u8(center+delta)
            composed = image(path,'RGB')
            visible = u8(composed.astype('f')+delta)
            visible[alpha>0] = composed[alpha>0]
            Image.fromarray(visible).save(args.out/name,compress_level=2)
            Image.fromarray(clean).save(args.out/'clean'/name,compress_level=2)
        log.append(dict(tick=k,file=name,plan=clock[k],sha256=digest(args.out/name),
                   preserved=skip,clean=hashlib.sha256(clean.tobytes()).hexdigest(),opacity=row['opacity'],
                   changed_pixels=int(np.count_nonzero(np.any(center!=clean,-1)))))
        if k%32==0:
            print(k,len(rows),flush=True)
    encode_movie(args.nex,args.out,spec['fps'],len(log))
    require(digest(receipt)==fingerprint,'take changed')
    publish(args.out/'receipt.json',dict(version='nex-steady/1',preview=False,job=spec,crop=doc['crop'],
        source_sha256={f:digest(HERE/f) for f in ('steady.py','steady.nex','flow.py','parallax.py','layers.py')},
        nex_sha256=digest(args.nex),take_sha256=fingerprint,frames=log,unet_calls=0,
        blink_sha256=digest(args.blink/'blink.json') if edits else None,
        movie_sha256=digest(args.out/'motion.avi'),elapsed_s=time.monotonic()-start,rss_bytes=rss()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('take','out','nex'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--blink',type=Path)
    render(p.parse_args())
