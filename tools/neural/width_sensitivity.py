"""Negative control for width measurements. Never changes review decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from digit_review import load, widths
from pose import FINGERS


def coverage(rgb,a,b):
    """Effective width. Integrate soft connected support along a subpixel line."""
    direction = b-a
    side = np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
    origin = a+np.linspace(.22,.87,17)[:,None]*direction
    locations = origin[:,None,:]+np.arange(-92,93)[None,:,None]*side/4
    x,y = locations.transpose(2,0,1)
    u,v = np.floor(x).astype(int),np.floor(y).astype(int)
    if u.min()<0 or v.min()<0 or u.max()+1>=rgb.shape[1] or v.max()+1>=rgb.shape[0]:
        raise ValueError('section crosses canvas')
    fx,fy = (x-u)[...,None],(y-v)[...,None]
    row = ((rgb[v,u]*(1-fx)+rgb[v,u+1]*fx)*(1-fy)
           +(rgb[v+1,u]*(1-fx)+rgb[v+1,u+1]*fx)*fy)
    center = np.median(row[:,84:101],axis=1)
    # A tip can land on the backdrop. Share color evidence with the
    # central sections while retaining the local illumination.
    center = .5*(center+np.median(center[2:11],axis=0))
    distance = np.linalg.norm(row-center[:,None,:],axis=2)
    support = 1/(1+(distance/65)**4)
    # Do not regain support after a gap on either side of the center line.
    l = np.minimum.accumulate(support[:,92::-1],axis=1)
    r = np.minimum.accumulate(support[:,92:],axis=1)
    return (l.sum(axis=1)+r.sum(axis=1)-support[:,92])/4


def sensitivity(control,method=widths):
    _,base = load(control)
    peaks = {}
    for chain in FINGERS:
        name = chain[0]
        _,start,_,tip = chain.split()
        best = dict(delta_px=-1)
        for i,(rgb,points) in enumerate(base):
            a,b = points[start],points[tip]
            w = method(rgb,a,b)
            for dx,dy in ((.5,0),(-.5,0),(0,.5),(0,-.5)):
                offset = np.asarray([dx,dy])
                v = method(rgb,a+offset,b+offset)
                error = abs(w-v)
                index = int(error.argmax())
                if round(float(error[index]),4)>best['delta_px']:
                    best = dict(delta_px=round(float(error[index]),4),frame=i,shift=[dx,dy],
                                section=index,original_px=round(float(w[index]),4),shifted_px=round(float(v[index]),4))
        peaks[name] = best
    return peaks


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    root = p.parse_args().folder
    print(json.dumps(dict(original=sensitivity(root),continuous=sensitivity(root,coverage)),indent=2))
