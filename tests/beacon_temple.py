"""Compare the unretouched turn with the one-side intervention. Report all failures."""
import argparse
from pathlib import Path
import json

import numpy as np

from beacon_measure import m,obs,require,digest


def compare(before,after,check_files=False):
    raw=m.manifest(before/'result.json')
    repair=m.manifest(after/'temple.json')
    a,b=raw['frames'],repair['frames']
    subject=repair['role']
    require(len(a)==len(b)==280 and repair['parent']==digest(before/'result.json'),'unrelated takes')
    require(raw['audio']['stems']==repair['audio']['stems'] and repair['unet']==8,'score or budget')
    pre,post=obs(before/'obs.jsonl'),obs(after/'obs.jsonl')
    edits=[]
    unmatched=[]
    peak={}
    for k,(f,g) in enumerate(zip(a,b)):
        require(k==f['tick']==g['tick'] and g['role']==f['role'],'unexpected frame')
        if check_files:
            for root,doc in ((before,f),(after,g)):
                require(digest(root/f'frame_{k:03d}.png')==doc['sha256'],'changed pixels')
        if f['role']!=subject:
            require(f==g,'other actor changed')
            continue
        if f['sha256']!=g['sha256']:
            edits.append(k)
        if not pre[k] or not post[k]:
            unmatched.append(k)
            continue
        for part in ('leftEye','rightEye','nose','outerLips'):
            motion=(np.mean(pre[k][part],0)-np.mean(post[k][part],0))*[704,396]
            pixels=float(np.linalg.norm(motion))
            if part not in peak or pixels>peak[part]['px']:
                peak[part]=dict(tick=k,px=pixels)
    covered=[f for f in b if f['role']==subject]
    require(all(0<=f['remaining']<=f['tested'] and 0<=f['outside']<=f['tested'] for f in covered),'mask')
    return dict(target_frames=len(covered),unchanged_partner=280-len(covered),
                changed=edits,missing=unmatched,max_landmark_shift=peak,
                samples={key:sum(f[key] for f in covered) for key in ('tested','outside','remaining')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.before,a.after,True),indent=2))
