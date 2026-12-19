"""Measure aligned patch acceleration and detail with a fixed independent landmark tracker."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from depth_keys import publish
from depth_review import landmarks,patches,center,stats
from flow import sample
from parallax import relief
from render import digest
from steady import image,read_plate
from worker import require


def metrics(colors,points,observed):
    # Retain the native 8-bit units. Use all patches with equal weights.
    z = np.stack(colors)
    time = abs(np.diff(z,n=2,axis=0)).mean((2,3))
    size = round(z.shape[2]**.5)
    crop = z.reshape(len(z),4,size,size,3)
    grad = .5*sum(np.abs(np.diff(crop,axis=axis)).mean((2,3,4)) for axis in (2,3))
    drift = np.abs(z[1:]-z[0]).mean((2,3))
    out = dict(second_difference=float(time.mean()),per_region=time.mean(0).tolist(),
               gradient=float(grad.mean()),drift=float(drift.mean()),clean_px=stats(points),
               detected=sum(p is not None for p in observed))
    return out


def evaluate(take,after,blink=None):
    before = json.loads((take/'receipt.json').read_bytes())
    fixed = json.loads((after/'receipt.json').read_bytes())
    require(fixed['take_sha256']==digest(take/'receipt.json') and fixed['job']==before['job']
            and fixed['crop']==before['crop'] and fixed['version']=='nex-steady/1','not a matched trial')
    require(digest(after/'motion.avi')==fixed['movie_sha256'],'movie changed')
    src = blink or take
    doc = before
    if blink:
        doc = json.loads((blink/'blink.json').read_bytes())
        require(digest(blink/'blink.json')==fixed['blink_sha256'] and
                doc['take_sha256']==fixed['take_sha256'],'wrong edits')
    clean = [landmarks(d/'clean.jsonl') for d in [take,after]]
    total = [landmarks(src/('observations.jsonl' if blink else 'composed.jsonl')),
             landmarks(after/'composed.jsonl')]
    count = len(before['frames'])
    require(all(len(group)==count for group in [*clean,*total,doc['frames'],fixed['frames']]),'length')
    require(clean[0][0] and clean[0][0]==clean[1][0],'anchor drift')
    x,y = patches(clean[0][0])
    top = before['crop'][1]
    colors,points = [[],[]],[[],[]]
    preserved,covered,changed = [],0,0
    for k,row in enumerate(before['frames']):
        out = fixed['frames'][k]
        name = f'frame_{k:03d}.png'
        orig = doc['frames'][k]
        require(out['opacity']==row['opacity'] and out['file']==row['file']==name
                and out['plan']==row['plan'] and digest(src/name)==orig['sha256']
                and digest(after/name)==out['sha256'],'input mismatch')
        if k in (0,count-1) or orig.get('amount',0)!=0 or out['preserved']:
            require(out['sha256']==orig['sha256'] and row['clean']==out['clean'],'protected edit changed')
            preserved.append(k)
        mask = image(take/'opacity'/name,'L')>0
        diff = (image(src/name,'RGB')!=image(after/name,'RGB')).any(-1)
        require(not (diff&mask).any(),'foreground changed')
        covered += int(mask.sum())
        changed += int(diff.sum())
        s,t,_,_ = relief(x+32,y+top,row['plan'],before['job'])
        u,v = s-32.5,t-top-.5
        require(min(u.min(),v.min())>=0 and max(u.max(),v.max())<=447,'patch out of frame')
        expect = np.stack([u.mean(1),v.mean(1)],1)+.5
        for i,(d,r) in enumerate([(take,row),(after,out)]):
            colors[i].append(sample(read_plate(d,r),u,v))
            face = clean[i][k]
            points[i].append(float(np.linalg.norm(center(face)-expect,axis=-1).mean()) if face else None)
    summary = [metrics(*args) for args in zip(colors,points,total)]
    a,b = summary
    return dict(before=a,after=b,ratio=dict(temporal=b['second_difference']/a['second_difference'],
        sharpness=b['gradient']/a['gradient']),frames=count,preserved=preserved,
        opaque_pixels=covered,changed_pixels=changed,take_sha256=fixed['take_sha256'],
        steady_sha256=digest(after/'receipt.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('take','after','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--blink',type=Path)
    a = p.parse_args()
    report = evaluate(a.take,a.after,a.blink)
    publish(a.out,report)
    print(json.dumps(report))
