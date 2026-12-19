"""Measure visible changes in generated PNGs independently of the NEX control field."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from depth_keys import publish
from portrait_cast import manifest
from render import digest
from worker import require


def frame(root,k):
    with Image.open(root/f'frame_{k:03d}.png') as im:
        require(im.size==(512,512) and im.mode=='RGB','expected generated portrait')
        return np.asarray(im.convert('L'),dtype='f')


def observations(root):
    result = {}
    for line in (root/'obs.jsonl').read_text().splitlines():
        r = json.loads(line)
        k = int(r['file'][6:-4])
        require(k not in result and r['file']==f'frame_{k:03d}.png','observation order')
        faces = r['faces']
        result[k] = faces[0] if len(faces)==1 and all(faces[0].get(key)
            for key in ('leftEye','rightEye','nose','outerLips')) else None
    return result


def height(face,key):
    p = np.asarray(face[key])*512
    d = p[p[:,0].argmax()]-p[p[:,0].argmin()]
    d /= np.linalg.norm(d)
    return float(np.ptp(p@[-d[1],d[0]]))


def locate(a,b,cx,cy,w,h,rx,ry):
    """Discrete patch search plus a subpixel quadratic minimum on both axes."""
    x,y = round(cx),round(cy)
    x0,y0,x1,y1 = x-w,y-h,x+w+1,y+h+1
    require(x0>=rx and y0>=ry and x1+rx<=512 and y1+ry<=512,'patch outside image')
    template = a[y0:y1,x0:x1]
    require(template.std()>0,'featureless patch')
    window = b[y0-ry:y1+ry,x0-rx:x1+rx]
    v = np.lib.stride_tricks.sliding_window_view(window,template.shape)
    cost = np.mean((v-template)**2,axis=(2,3),dtype='d')
    i,j = np.unravel_index(cost.argmin(),cost.shape)
    def sub(c,k):
        if k==0 or k==len(c)-1 or c[k]==0:
            return float(k)
        den = c[k-1]+c[k+1]-2*c[k]
        return float(k+.5*(c[k-1]-c[k+1])/den) if den>0 else float(k)
    return [sub(cost[i],j)-rx,sub(cost[:,j],i)-ry]


def check(root):
    doc = manifest(root/'take.json')
    rows = doc['frames']
    require(doc['version']=='nex-attention/1' and rows,'empty render')
    for r in rows:
        require(r['file']==f"frame_{r['tick']:03d}.png" and digest(root/r['file'])==r['sha256'],'changed frame')
    if not doc['preview']:
        require([r['tick'] for r in rows]==list(range(doc['inputs']['score']['intervals']+1)) and
                digest(root/'motion.avi')==doc['movie_sha256'] and rows[0]['sha256']==rows[-1]['sha256'],
                'incomplete timeline')
    return doc


def fixed(lips,both,glance):
    a,b,g = (check(root) for root in (lips,both,glance))
    require(dict(a['inputs'],mouth_only=False)==b['inputs'] and a['inputs']['mouth_only']
            and dict(g['inputs'],score=b['inputs']['score'])==b['inputs'],'different actor or decoder')
    require(a['inputs']['score']['still'] and not a['inputs']['score']['blinks'] and
            len(a['frames'])==len(b['frames'])==49,'expected the fixed study')
    rig = b['inputs']['rig']
    require(len({x['frames'][0]['sha256'] for x in [a,b,g]})==1,'different starting frames')
    before,after = observations(lips),observations(both)
    require(set(before)==set(after)==set(range(49)),'missing observations')
    source,smile = frame(lips,24),frame(both,24)
    x,y,r,_ = rig['mouth']
    region = np.s_[int(y-r*.32):int(y+r*.32),int(x-r):int(x+r)]
    mouth_error = float(np.abs(source[region]-smile[region]).mean())
    result = {}
    for side,(key,(cx,cy,w,h,roll)) in enumerate(zip(['leftEye','rightEye'],rig['eyes'])):
        bx,by = cx+(2*side-1)*.32*w,cy+1.05*w
        d = max(4,round(w*.32))
        radius = round(.34*w)
        shift = locate(source,smile,bx,by,d,d,radius,radius)
        eye = [locate(frame(glance,0),frame(glance,k),cx,cy,round(.32*w),
                      max(2,round(.50*h)),round(.42*w),3)[0] for k in [16,42]]
        values = []
        for t in range(22,30):
            if before[t] and after[t]:
                values.append([height(z[t],key) for z in (before,after)])
        require(values,'missing eyes')
        opening = np.mean(values,axis=0)
        result[key]=dict(height_px=opening.tolist(),narrowing=float(1-opening[1]/opening[0]),
                         cheek_up_px=-shift[1],gaze_dx_px=eye,observed=len(values))
    return dict(sides=result,mouth_luma_mae=mouth_error,
                achieved=all(p['narrowing']>0 and p['cheek_up_px']>0 and
                             p['gaze_dx_px'][0]<0<p['gaze_dx_px'][1] for p in result.values()))


def series(folder):
    doc = check(folder)
    require(not doc['preview'],'full clip required')
    rig = doc['inputs']['rig']
    observed = observations(folder)
    require(set(observed)==set(range(len(doc['frames']))),'incomplete observations')
    blinks = doc['inputs']['score']['blinks']
    missed = [k for k,v in observed.items() if v is None]
    openings = {}
    for name in ('leftEye','rightEye'):
        openings[name] = [[k,None if observed[k] is None else height(observed[k],name)]
                          for k in [0,*blinks,len(observed)-1]]
    ref = frame(folder,0)
    # Hold a patch at the bridge of the nose. Find it again in the
    # observed pixels, independently of the lens equations.
    x,y = rig['nose']
    span = rig['eyes'][1][0]-rig['eyes'][0][0]
    radius = max(5,round(span*.078))
    y += .066*span
    size = max(8,round(span*.128))
    center = ref[round(y)-radius:round(y)+radius+1,round(x)-radius:round(x)+radius+1]
    samples = []
    for k in range(0,len(observed),4):
        rgb = frame(folder,k)
        dx,dy = locate(ref,rgb,x,y,radius,radius,size,size)
        u,v = round(x)+round(dx),round(y)+round(dy)
        probe = rgb[v-radius:v+radius+1,u-radius:u+radius+1]
        corr = float(np.corrcoef(center.ravel(),probe.ravel())[0,1]) if probe.std()>0 else 0.
        samples.append([k,dx,dy,corr])
    corr = [r[3] for r in samples]
    n = len(doc['frames'])
    return dict(samples=samples,frames=n,missing=missed,apertures=openings,
                tracked=len(samples),nose_median=float(np.median(corr)),nose_min=float(min(corr)),
                distinct=len(set(r['sha256'] for r in doc['frames'])),
                endpoints=doc['frames'][0]['sha256']==doc['frames'][-1]['sha256'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('lips','both','glance','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    summary = fixed(args.lips,args.both,args.glance)
    publish(args.out,summary)
    print(summary)
