"""Score movement on matching frames and independently verify the protected area."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_keys import publish
from depth_review import landmarks
from parallax import relief
from render import digest
from steady import image
from worker import require


def corners(face):
    p = np.asarray(face['outerLips'])*448
    return p[[p[:,0].argmin(),p[:,0].argmax()]]


def score(rows,before,after,times):
    require(len(rows)==len(before)==len(after),'missing observations')
    a,b,c,d = times
    lift,spread,amount = [],[],[]
    for k in range(a,d+1):
        if before[k] is None or after[k] is None:
            continue
        left,right = corners(before[k])
        u,v = corners(after[k])
        width = float(right[0]-left[0])
        require(width>4,'unusable landmark span')
        lift.append((k,(left[1]-u[1])/width,(right[1]-v[1])/width))
        spread.append((k,float((v[0]-u[0])/width-1)))
        amount.append(np.mean(rows[k]['activation'][:2]))
    require(any(b<=k<=c for k,*_ in lift) and len(lift)>=3,'missing active samples')
    apex = [x[1:] for x in lift if b<=x[0]<=c]
    corners_up = np.mean(apex,axis=0)
    width_gain = np.mean([s for k,s in spread if b<=k<=c])
    rise = np.array([.5*(l+r) for _,l,r in lift])
    correlation = np.corrcoef(amount,rise)[0,1] if rise.std()>0 and np.std(amount)>0 else 0.
    complete = all(p is not None for p in before+after)
    return dict(corners_up=corners_up.tolist(),width_gain=float(width_gain),correlation=float(correlation),
                clean_detections=sum(p is not None for p in after),tracked=len(lift),
                passed=bool(complete and width_gain>=.04 and min(corners_up)>=.04 and correlation>.75),
                samples=[[k,float(l),float(r),s] for (k,l,r),(_,s) in zip(lift,spread)])


def audit(src,take,folder):
    doc = json.loads((folder/'gesture.json').read_bytes())
    base = json.loads((src/'receipt.json').read_bytes())
    rows = doc['frames']
    require(not doc['preview'] and len(rows)==len(base['frames']) and doc['job']==base['job']
            and doc['source_sha256']==digest(src/'receipt.json')
            and doc['take_sha256']==digest(take/'receipt.json')
            and doc['movie_sha256']==digest(folder/'motion.avi'),'source mismatch')
    zero,changed,masked = 0,0,0
    spec = doc['expression']
    cx,cy,r = spec['lips']
    for k,(row,old) in enumerate(zip(rows,base['frames'])):
        name = f'frame_{k:03d}.png'
        require(row['tick']==k and row['file']==name and digest(src/name)==old['sha256']
                and digest(folder/name)==row['sha256'] and digest(folder/'clean'/name)==row['clean_png'],
                'changed input or output')
        if not spec['ticks'][0]<k<spec['ticks'][-1]:
            require(row['sha256']==old['sha256'] and not any(row['activation']),'changed neutral frame')
            zero += 1
            continue
        alpha = image(take/'opacity'/name,'L')
        require(hashlib.sha256(alpha.tobytes()).hexdigest()==old['opacity'],'changed matte')
        diff = (image(src/name,'RGB')!=image(folder/name,'RGB')).any(-1)
        # Independent conservative bound from forward projection of the
        # entire calibrated support. Do not reuse the renderer's inverse.
        y,x = np.mgrid[-1.25:1.25:31j,-2:2:49j]
        u,v,_,_ = relief(cx+r*x,cy+r*y,old['plan'],doc['job'])
        j,i = np.ogrid[:448,:448]
        outside = ((i+32.5<u.min()-1)|(i+32.5>u.max()+1)|
                   (j+base['crop'][1]+.5<v.min()-1)|(j+base['crop'][1]+.5>v.max()+1))
        require(not diff[outside|(alpha==255)].any() and int(diff.sum())==row['changed'],'leaked edit')
        masked += int((outside|(alpha==255)).sum())
        changed += int(diff.sum())
    require(changed>0,'no visible change')
    s = score(rows,landmarks(src/'clean.jsonl'),landmarks(folder/'clean.jsonl'),spec['ticks'])
    for name,where in [('source',src),('edited',folder)]:
        seen = landmarks(where/'composed.jsonl')
        require(len(seen)==len(rows),'missing composite')
        s[name+'_visible'] = sum(p is not None for p in seen)
    return dict(measurements=s,frames=len(rows),unchanged=zero,protected_pixels=masked,
                modified_pixels=changed,method=doc['method'],source=doc['source_sha256'],
                receipt=digest(folder/'gesture.json'),movie=doc['movie_sha256'],decode_s=doc['seconds'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source','take','folder','out'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    data = audit(a.source,a.take,a.folder)
    publish(a.out,data)
    print({k:v for k,v in data['measurements'].items() if k!='samples'})
