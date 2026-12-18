"""Supplemental diagnostics for a studio turn with a known visible side.

Keep the original motion review, including its decisions and flags.
An eye patch measures appearance. It cannot establish identity.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from motion import parse_motion
from review import detail_energy, read_image
from worker import require


def patch(face,keys,rgb,direction,rx):
    h,w = rgb.shape[:2]
    parts = []
    for key in keys:
        raw = np.asarray(face.get(key,[]),dtype=float)
        require(raw.ndim==2 and raw.shape[1]==2 and 3<=len(raw)<=128 and
                np.all((raw>=0)&(raw<=1)), 'invalid landmark group')
        parts.append(raw.mean(axis=0)*[w,h])
    center = min(parts,key=lambda p:direction*p[0])
    x,y = np.rint(center).astype(int)
    require(rx<=x<=w-rx and 12<=y<=h-12,'crop out of frame')
    return rgb[y-12:y+12,x-rx:x+rx].astype('f'),center


def measure(folder,direction):
    d = json.loads((folder/'receipt.json').read_bytes())
    job = d['job']
    parse_motion(job)
    frames = d['frames']
    obs = [json.loads(line) for line in (folder/'observations.jsonl').read_bytes().splitlines()]
    require(len(frames)==len(obs)==job['frames'],'incomplete sequence')
    rows = []
    for i,(record,frame) in enumerate(zip(frames,obs)):
        rgb = read_image(folder,record,f'frame_{i:03d}.png')
        require(frame['file']==record['file'] and len(frame['faces'])==1,'ambiguous observation')
        face = frame['faces'][0]
        require(rgb.shape[:2]==(job['height'],job['width']),'canvas mismatch')
        eye,p = patch(face,('leftEye','rightEye'),rgb,direction,16)
        mouth,q = patch(face,('outerLips',),rgb,direction,24)
        strip = rgb[:,:32].astype('f')
        if i==0:
            first_eye,first_mouth,first_strip = eye,mouth,strip
            energy = detail_energy(eye)
            require(energy>0,'flat eye patch')
        def mae(a,b):
            return round(float(np.mean(np.abs(a-b)))/255,6)
        row = dict(eye_mae=mae(eye,first_eye),mouth_mae=mae(mouth,first_mouth),
                   eye_detail=round(detail_energy(eye)/energy,5),
                   left_strip_mae=mae(strip,first_strip))
        if i:
            row['max_step_px'] = round(float(max(np.linalg.norm(p-last_p),np.linalg.norm(q-last_q))),3)
        rows.append(row)
        last_p,last_q = p,q
    return dict(side='left' if direction<0 else 'right',frames=rows,
                peak_step_px=max(r['max_step_px'] for r in rows[1:]))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--facing',choices=['left','right'],required=True)
    args = p.parse_args()
    print(json.dumps(measure(args.folder,-1 if args.facing=='left' else 1),indent=2))
