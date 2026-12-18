"""Track all five projected finger chains against the same wrist-only shot."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from chord import plan
from digit_review import load, widths
from motion_review import evaluate
from pose import FINGERS
from worker import require


def review(folder,control,nex):
    data,images = load(folder)
    ref,base = load(control)
    job = data['job']
    require('hand' in job and {k:v for k,v in job.items() if k!='hand'}==ref['job']
            and data['noise_sha256']==ref['noise_sha256'] and data['track']==ref['track'],
            'unmatched wrist control')
    obs = [json.loads(line) for line in (folder/'observations.jsonl').read_bytes().splitlines()]
    wrist = evaluate(folder,'wave',lambda _:obs)
    with tempfile.TemporaryDirectory() as tmp:
        track = [plan(nex,Path(tmp),job,t) for t in data['track']]
    require(track==data['hand_track'],'inconsistent finger trajectories')
    pivot = np.array(job['joint']['pivot'])
    rows = []
    flags = set(wrist['flags'])
    for i,((rgb,points),(old,prev)) in enumerate(zip(images,base)):
        angle = np.radians(data['track'][i]*job['joint']['degrees'])
        c,s = np.cos(angle),np.sin(angle)
        row = {}
        for chain,proof in zip(FINGERS,track[i]):
            name = proof['name']
            actual,reference = (np.array([p[k] for k in chain.split()]) for p in (points,prev))
            xy = np.asarray(proof['xyz'])[:,:2]
            target = (xy-pivot)@np.array([[c,s],[-s,c]])+pivot
            error = np.linalg.norm(target-actual,axis=1)
            # Follow each digit's own local axis so translation is not
            # mistaken for a change of width.
            change = widths(rgb,actual[1],actual[-1])-widths(old,reference[1],reference[-1])
            row[name] = dict(tip=round(float(error[-1]),3),joint=round(float(error.max()),3),
                             width=int(max(abs(change))),
                             travel=round(float(np.linalg.norm(actual[-1]-reference[-1])),3))
            for key,limit in [('tip',5),('joint',8),('width',4)]:
                if row[name][key]>limit:
                    flags.add(name+'-'+key)
            if i==len(images)-1 and row[name]['travel']<8:
                flags.add(name+'-limited-motion')
        rows.append(row)
    peak = {name:{key:max(r[name][key] for r in rows) for key in ('tip','joint','width')}
            for name in rows[0]}
    return dict(frames=rows,peaks=peak,wrist_degrees=wrist['change_degrees'],flags=sorted(flags),
                decision='reject' if flags else 'inspect-manually')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--nex',type=Path,required=True)
    a = p.parse_args()
    print(json.dumps(review(a.folder,a.control,a.nex.resolve()),indent=2))
