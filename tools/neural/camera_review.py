"""Compare a whole-frame camera move with independent, recorded facial landmarks."""
import argparse
import json
from pathlib import Path

import numpy as np
from motion import parse_motion
from render import digest
from worker import require

PARTS = ('leftEye','rightEye','nose','outerLips')


def centers(obs,files,size):
    frames = [json.loads(line) for line in obs.read_bytes().splitlines()]
    require([f['file'] for f in frames]==files,'wrong order or missing observations')
    data = []
    for frame in frames:
        require(len(frame['faces'])==1,'one visible face required')
        face = frame['faces'][0]
        sample = []
        for name in PARTS:
            points = np.asarray(face.get(name,[]),dtype=float)
            require(points.ndim==2 and points.shape[1]==2 and len(points)>=3 and
                    np.all((points>=0)&(points<=1)),'missing or off-canvas landmarks')
            sample.append(points.mean(axis=0)*size)
        data.append(sample)
    return np.asarray(data)


def camera(folder):
    r = json.loads((folder/'receipt.json').read_bytes())
    q = json.loads((folder/'double.json').read_bytes())
    require(q['original_receipt_sha256']==digest(folder/'receipt.json'),'wrong source')
    job = r['job']
    a = parse_motion(job)
    fields = job['layers']['fields']
    f = fields[0]
    size = [a.width,a.height]
    require(len(fields)==1 and f['box']==[0,0,*size] and f['cycles']==0 and f['wave']==0,
            'one uniform field required')
    data = centers(folder/'observations.jsonl',[v['file'] for v in q['frames']],size)
    require(len(data)==2*job['frames']-1,'expected original and intermediate observations')
    # Midpoint estimates target the midpoint of the two original poses.
    # No original landmark except the first is used for the predictions.
    target = []
    center = np.array(f['pivot'])
    for t in r['track']:
        theta = np.deg2rad(t*f['degrees'])
        c,s = np.cos(theta),np.sin(theta)
        pos = (data[0]-center)@np.array([[c,s],[-s,c]])*(1+t*f['zoom']/100)
        pos += center+t*np.asarray(f['move'])
        if target:
            target.append((target[-1]+pos)*.5)
        target.append(pos)
    residual = np.linalg.norm(data-target,axis=-1)
    def stats(x):
        return {key:dict(mean_px=round(float(column.mean()),4),peak_px=round(float(column.max()),4))
                for key,column in zip(PARTS,x.T)}
    return dict(frames=len(data),observations=digest(folder/'observations.jsonl'),
                original_excluding_anchor=stats(residual[2::2]),estimated=stats(residual[1::2]))


def still(folder):
    r = json.loads((folder/'receipt.json').read_bytes())
    q = r['job']
    x = centers(folder/'observations.jsonl',['base.png','image.png','consistent.png'],
                [q['width'],q['height']])
    displacement = np.linalg.norm(x[1:]-x[0],axis=-1)
    return {key:dict(zip(PARTS,map(float,np.round(row,4)))) for key,row in zip(('raw','consistent'),displacement)}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--still',action='store_true')
    opts = p.parse_args()
    print(json.dumps((still if opts.still else camera)(opts.folder),indent=2,allow_nan=False))
