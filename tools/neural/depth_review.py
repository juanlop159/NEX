"""Compare texture retention, observed landmarks and occlusion in paired renders."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from depth_keys import publish
from flow import sample
from parallax import relief
from render import digest
from worker import require


REGIONS = ('leftEye','rightEye','nose','outerLips')


def landmarks(path):
    data = [json.loads(s) for s in path.read_text().splitlines()]
    for i,row in enumerate(data):
        require(row['file']==f'frame_{i:03d}.png','landmark order')
    return [row['faces'][0] if len(row['faces'])==1 and all(
            row['faces'][0].get(key) for key in REGIONS) else None for row in data]


def center(face):
    return np.array([np.mean(face[k],axis=0) for k in REGIONS])*448


def stats(values):
    a = [x for x in values if x is not None]
    return dict(count=len(a),mean=float(np.mean(a)),p95=float(np.percentile(a,95)),
                max=float(max(a))) if a else dict(count=0,mean=None,p95=None,max=None)


def patches(face):
    # Calibrate once with the detector in the first unoccluded layer.
    p = center(face)
    half = max(4,round(np.linalg.norm(p[0]-p[1])*.123))
    y,x = np.mgrid[-half:half+1,-half:half+1]
    return (p[:,0,None]+x.reshape(-1),p[:,1,None]+y.reshape(-1))


def read(folder):
    receipt = json.loads((folder/'receipt.json').read_bytes())
    rows = receipt['frames']
    obs = [landmarks(folder/(k+'.jsonl')) for k in ('clean','composed')]
    require(not receipt['preview'] and all(len(v)==len(rows) for v in obs),'incomplete observations')
    require(digest(folder/'motion.avi')==receipt['movie_sha256'],'movie changed')
    return receipt,*obs


def analyze(folder,anchor):
    import hashlib
    rec,clean,composed = read(folder)
    rows,spec = rec['frames'],rec['job']
    require(clean[0]==anchor and anchor is not None,'different initial features')
    x,y = patches(anchor)
    top = rec['crop'][1]
    last,ref = None,None
    detail = []
    for tick,row in enumerate(rows):
        name = f'frame_{tick:03d}.png'
        require(row['tick']==tick and digest(folder/name)==row['sha256'],'frame mismatch')
        channels = []
        for k in ('clean','opacity'):
            a = np.asarray(Image.open(folder/k/name))
            require(hashlib.sha256(a.tobytes()).hexdigest()==row[k],'bad plate')
            channels.append(a.astype('f'))
        u,v,_,_ = relief(x+32,y+top,row['plan'],spec)
        u,v = u-32.5,v-top-.5
        require(min(u.min(),v.min())>=0 and max(u.max(),v.max())<=447,'patch off screen')
        Z = sample(channels[0],u,v)
        if tick==0:
            ref = Z
        cover = sample(channels[1],u,v).mean(1)/255
        expected = np.stack([u.mean(1),v.mean(1)],1)+.5
        def residual(face):
            return float(np.linalg.norm(center(face)-expected,axis=-1).mean()) if face else None
        delta = float(abs(last-Z).mean()) if tick else None
        last = Z
        detail.append(dict(tick=tick,coverage=cover.tolist(),error=abs(ref-Z).mean((1,2)).tolist(),
                           flicker=delta,clean_px=residual(clean[tick]),composed_px=residual(composed[tick])))
    error = np.array([v['error'] for v in detail])
    cover = np.array([v['coverage'] for v in detail])
    return dict(summary=dict(frames=len(rows),guide=spec['guide'],patch_mae=float(error[1:].mean()),
                by_region=dict(zip(REGIONS,error[1:].mean(0).tolist())),final_mae=float(error[-1].mean()),
                changes=stats([r['flicker'] for r in detail]),clean_px=stats([r['clean_px'] for r in detail]),
                composed_px=stats([r['composed_px'] for r in detail]),
                obscured=int((cover.max(1)>.5).sum()),final_max_opacity=float(cover[-1].max()),
                max_opacity=float(cover.max())),detail=detail)


def compare(main,control):
    a,clean,_ = read(main)
    b,_,_ = read(control)
    require(a['job']['guide']>0 and dict(a['job'],guide=0)==b['job'] and
            all(a[k]==b[k] for k in ('crop','keys_sha256','source_sha256','subject_sha256','prop_sha256'))
            and [[f[k] for f in a['frames']] for k in ('latent','opacity','plan')]==
                [[f[k] for f in b['frames']] for k in ('latent','opacity','plan')],'unmatched control')
    return {k:analyze(p,clean[0]) for k,p in [('memory',main),('control',control)]}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    result = compare(args.folder/'render',args.folder/'control')
    publish(args.out,result)
    print(json.dumps({k:v['summary'] for k,v in result.items()}))
