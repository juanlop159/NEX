"""Read-only temporal diagnostics. No biometric matching or automatic approval."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from features import geometry
from motion import parse_motion
from pose import assess, observe
from render import WEIGHTS, digest
from review import read_image


def portrait(frame,rgb):
    """Compare eye-aligned local appearance, separate from yaw."""
    h,w = rgb.shape[:2]
    parts,span = geometry(frame,w,h)
    centers = [np.mean(p,axis=0) for p in parts]
    left,right = sorted(centers[:2],key=lambda v:v[0])
    axis = (right-left)/span
    normal = np.array([-axis[1],axis[0]])
    nose = float((centers[2]-(left+right)/2)@axis/span)
    # Sample a small neighbourhood of each landmark group in local axes.
    # This alignment is diagnostic only. No sampled pixels enter the model.
    y,x = np.mgrid[-7.5:8,-7.5:8]
    offsets = (x[:,:,None]*axis+y[:,:,None]*normal)*(.52*span/16)
    samples = []
    for center in (left,right,*centers[2:]):
        u,v = np.rint(center+offsets).astype(int).transpose(2,0,1)
        if u.min()<0 or u.max()>=w or v.min()<0 or v.max()>=h:
            raise ValueError('off-canvas landmarks')
        samples.append(rgb[v,u])
    return nose,np.array(samples,dtype=float)


def travel(values,flags):
    if len(values)<2:
        flags.add('insufficient-pose-data')
        return None
    relative = np.degrees(np.unwrap(np.radians(values)))
    span = float(np.ptp(relative))
    if span<5:
        flags.add('insufficient-rotation')
    if np.abs(np.diff(relative)).max()>25:
        flags.add('pose-jump')
    return round(span,3)


def evaluate(folder,mode,observer):
    d = json.loads((folder/'receipt.json').read_text())
    job = d['job']
    parse_motion(job)
    if (d['version']!='nex-motion/1' or d['weights']!=WEIGHTS or
            len(d['frames'])!=job['frames'] or digest(folder/'motion.avi')!=d['movie_sha256']):
        raise ValueError('incomplete or inconsistent sequence')
    files = [folder/f'frame_{i:03d}.png' for i in range(job['frames'])]
    pixels = [read_image(folder,r,path.name) for path,r in zip(files,d['frames'])]
    if any(frame.shape[:2]!=(job['height'],job['width']) for frame in pixels):
        raise ValueError('unexpected canvas')
    frames = observer(files)
    if [f['file'] for f in frames]!=[p.name for p in files]:
        raise ValueError('observations do not match sequence')
    flags = set()
    rows,angles,deltas = [],[],[]
    anchor = None
    for i,(frame,rgb) in enumerate(zip(frames,pixels)):
        row = dict(file=files[i].name)
        if i:
            delta = float(np.abs(rgb.astype(float)-pixels[i-1]).mean()/255)
            row['pixel_mae'] = round(delta,6)
            if delta==0:
                flags.add('duplicate-frame')
            if delta>.12:
                flags.add('large-pixel-step')
            deltas.append(delta)
        if mode=='turn':
            row['faces'] = len(frame['faces'])
            if row['faces']!=1:
                flags.add('expected-one-face')
            else:
                yaw = frame['faces'][0].get('yaw')
                if yaw is None or not math.isfinite(yaw[0][0]):
                    flags.add('missing-yaw')
                else:
                    row['yaw_degrees'] = round(math.degrees(yaw[0][0]),3)
                    angles.append(row['yaw_degrees'])
                try:
                    nose,patches = portrait(frame,rgb)
                    row['nose_offset'] = round(nose,5)
                    if i==0:
                        anchor = patches
                    if anchor is not None:
                        row['feature_mae'] = round(float(np.abs(patches-anchor).mean()/255),6)
                except ValueError:
                    flags.add('unreliable-feature-geometry')
        elif mode=='wave':
            row['hand'] = assess(frame,files[i],job['width'],job['height'])
            flags.update(row['hand']['flags'])
            if row['hand'].get('visible')==21:
                hand = frame['hands'][0]
                p,q = hand['VNHLKWRI'],hand['VNHLKMMCP']
                angle = math.atan2((q['x']-p['x'])*job['width'],(p['y']-q['y'])*job['height'])
                row['wrist_degrees'] = round(math.degrees(angle),3)
                angles.append(row['wrist_degrees'])
        else:
            raise ValueError('unknown pose')
        rows.append(row)
    span = travel(angles,flags)
    return dict(mode=mode,frames=rows,pixel_mae=round(sum(deltas)/len(deltas),6),
                rotation_range_degrees=span,flags=sorted(flags),
                decision='reject' if flags else 'inspect-manually')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--mode',choices=['turn','wave'],required=True)
    p.add_argument('--landmarks',type=Path,required=True)
    a = p.parse_args()
    print(json.dumps(evaluate(a.folder,a.mode,lambda files: observe(a.landmarks,files)),indent=2))
