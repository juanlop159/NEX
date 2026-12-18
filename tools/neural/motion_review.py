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
from review import read_image, detail_energy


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
    return nose,np.array(samples,dtype=float),math.degrees(math.atan2(axis[1],axis[0]))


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
    n = job['frames']
    if len(d['track'])!=n or len(d['sharing'])!=job['steps']:
        raise ValueError('missing temporal schedule')
    for i,value in enumerate(d['track']):
        t = i/(n-1)
        if not math.isclose(value,t*t*(3-2*t),abs_tol=1e-14,rel_tol=0):
            raise ValueError('invalid motion trajectory')
    if len(set(r['sha256'] for r in d['frames']))<n:
        raise ValueError('repeated image in generated sequence')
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
    previous_yaw = None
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
        if mode in ('turn','tilt'):
            row['faces'] = len(frame['faces'])
            if row['faces']!=1:
                flags.add('expected-one-face')
            else:
                yaw = frame['faces'][0].get('yaw')
                if yaw is None or not math.isfinite(yaw[0][0]):
                    flags.add('missing-yaw')
                else:
                    row['yaw_degrees'] = round(math.degrees(yaw[0][0]),3)
                    if previous_yaw is not None and abs(row['yaw_degrees']-previous_yaw)>25:
                        flags.add('yaw-jump')
                    previous_yaw = row['yaw_degrees']
                    if mode=='turn':
                        angles.append(previous_yaw)
                try:
                    nose,patches,tilt = portrait(frame,rgb)
                    row['eye_angle'] = round(tilt,3)
                    if mode=='tilt':
                        angles.append(tilt)
                    row['nose_offset'] = round(nose,5)
                    energy = float(np.mean([detail_energy(p) for p in patches]))
                    if i==0:
                        anchor = patches
                        source_energy = energy
                    if anchor is not None:
                        row['feature_mae'] = round(float(np.abs(patches-anchor).mean()/255),6)
                        if source_energy>0:
                            ratio = energy/source_energy
                            row['feature_detail_ratio'] = round(ratio,5)
                            if ratio<.55:
                                flags.add('feature-detail-loss')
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
    change = None
    if len(angles)==len(rows):
        relative = np.degrees(np.unwrap(np.radians(angles)))
        change = round(float(relative[-1]-relative[0]),3)
        if 'joint' in job:
            goal = job['joint']['degrees']
            if abs(change-goal)>max(3,.25*abs(goal)):
                flags.add('missed-joint-target')
            if np.min(np.sign(goal)*np.diff(relative)) < -2:
                flags.add('reversed-joint')
    elif 'joint' in job:
        flags.add('incomplete-joint-track')
    if 'head' in job:
        head = job['head']
        if mode!='turn' or len(angles)!=len(rows):
            flags.add('incomplete-head-track')
        else:
            start,end = head['start'][3],head['finish'][3]
            if max(abs(angles[0]-start),abs(angles[-1]-end))>max(3,.25*abs(end-start)):
                flags.add('missed-head-target')
            if np.min(np.sign(end-start)*np.diff(relative)) < -2:
                flags.add('reversed-head')
    return dict(mode=mode,frames=rows,pixel_mae=round(sum(deltas)/len(deltas),6),
                rotation_range_degrees=span,change_degrees=change,flags=sorted(flags),
                decision='reject' if flags else 'inspect-manually')


def compact(report):
    # All flags survive compaction. Detailed measurements stay on disk.
    return dict(decision=report['decision'],flags=report['flags'],frames=len(report['frames']),
                change_degrees=report['change_degrees'],pixel_mae=report['pixel_mae'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--mode',choices=['turn','wave','tilt'],required=True)
    p.add_argument('--landmarks',type=Path,required=True)
    p.add_argument('--compact',type=Path,metavar='REPORT',
                   help='save the full review to a fresh file and print a short decision')
    a = p.parse_args()
    report = evaluate(a.folder,a.mode,lambda files: observe(a.landmarks,files))
    if a.compact:
        with a.compact.open('x') as f:
            f.write(json.dumps(report,indent=2)+'\n')
        print(json.dumps(compact(report),separators=(',',':')))
    else:
        print(json.dumps(report,indent=2))
