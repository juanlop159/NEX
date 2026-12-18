"""Measure projected finger motion against a matched wrist-only control.
The screen observations cannot certify anatomical depth or identity.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from motion import parse_motion
from pose import open_hand
from render import WEIGHTS
from review import read_image
from worker import require


def load(folder):
    d = json.loads((folder/'receipt.json').read_bytes())
    parse_motion(d['job'])
    n = d['job']['frames']
    obs = [json.loads(s) for s in (folder/'observations.jsonl').read_bytes().splitlines()]
    require(d['weights']==WEIGHTS and n==len(obs)==len(d['frames'])==len(d['track']),
            'incomplete motion evidence')
    rows = []
    w,h = d['job']['width'],d['job']['height']
    for i,(o,record) in enumerate(zip(obs,d['frames'])):
        name = f'frame_{i:03d}.png'
        rgb = read_image(folder,record,name)
        require(o['file']==name and rgb.shape[:2]==(h,w) and not open_hand(o,w,h)['flags'],
                'requires one reliably tracked open hand')
        hand = o['hands'][0]
        points = {k.removeprefix('VNHLK'):np.array([v['x']*w,v['y']*h]) for k,v in hand.items() if k.startswith('VNHLK')}
        rows.append((rgb.astype(float),points))
    return d,rows


def widths(rgb,p,q):
    """Widths across the distal part of a neighbouring finger, in control coordinates."""
    axis = q-p
    normal = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
    centers = p+np.linspace(.22,.87,17)[:,None]*axis
    line = centers[:,None,:]+np.arange(-23,24)[None,:,None]*normal
    x,y = np.rint(line).astype(int).transpose(2,0,1)
    h,w = rgb.shape[:2]
    require(x.min()>=0 and x.max()<w and y.min()>=0 and y.max()<h,'off-canvas section')
    samples = rgb[y,x]
    colors = np.median(samples[:,21:26],axis=1)
    inside = np.linalg.norm(samples-colors[:,None,:],axis=2)<65
    require(inside[:,23].all(),'indeterminate center line')
    return (np.cumprod(inside[:,22::-1],axis=1).sum(axis=1)+
            np.cumprod(inside[:,23:],axis=1).sum(axis=1))


def measure(folder,control):
    d,rows = load(folder)
    ref,base = load(control)
    job = d['job']
    require('digit' in job and {k:v for k,v in job.items() if k!='digit'}==ref['job'] and
            d['track']==ref['track'] and d['noise_sha256']==ref['noise_sha256'] and
            len(d['digit_track'])==len(rows),'unmatched control')
    name = job['digit']['name']
    j = 'IMRP'.index(name)
    adjacent = 'IMRP'[max(0,j-1):j+2].replace(name,'')
    origin = np.array(job['joint']['pivot'])
    result = []
    for i,((rgb,pts),(old,prev)) in enumerate(zip(rows,base)):
        theta = np.radians(d['track'][i]*job['joint']['degrees'])
        c,s = np.cos(theta),np.sin(theta)
        xyz = np.asarray(d['digit_track'][i]['xyz'])
        require(xyz.shape==(4,3) and np.all(np.isfinite(xyz)),'bad projection')
        target = (xyz[:,:2]-origin)@np.array([[c,s],[-s,c]])+origin
        chain = np.array([pts[name+k] for k in ('MCP','PIP','DIP','TIP')])
        error = np.linalg.norm(target-chain,axis=1)
        other = max(np.linalg.norm(pts[k+'TIP']-prev[k+'TIP']) for k in 'TIMRP' if k!=name)
        diffs = []
        for key in adjacent:
            a,b = prev[key+'PIP'],prev[key+'TIP']
            diffs.extend(abs(widths(rgb,a,b)-widths(old,a,b)))
        result.append(dict(tip_error_px=round(float(error[-1]),3),
                           max_joint_error_px=round(float(error.max()),3),
                           other_tip_drift_px=round(float(other),3),
                           adjacent_width_delta_px=int(max(diffs)),
                           tip_travel_vs_control_px=round(float(np.linalg.norm(chain[-1]-prev[name+'TIP'])),3)))
    flags = []
    for key,limit in [('tip_error_px',5),('max_joint_error_px',8),('other_tip_drift_px',4),
                      ('adjacent_width_delta_px',4)]:
        if max(r[key] for r in result)>limit:
            flags.append(key)
    if result[-1]['tip_travel_vs_control_px']<8:
        flags.append('insufficient-independent-motion')
    return dict(frames=result,flags=flags,decision='reject' if flags else 'inspect-manually',
                backend=d['backend'],control_backend=ref['backend'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('control',type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.folder,args.control),indent=2))
