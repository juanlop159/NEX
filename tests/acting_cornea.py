"""Compare optical centres with independent geometry and sample the actual eye shader."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2

from acting_movie import ROOT
from performance import geometry
from glints import centres,glints,lateral
from optics import lens


def normal(x):
    return x/np.linalg.norm(x)


def reference(signal):
    u,v,light,_,angle=signal
    offset=np.deg2rad(angle)
    axis=np.array([np.cos(offset),0.,-np.sin(offset)])
    pos=np.array([[5*u,5*v,4.35],[-11.41,-4.62,3.78]])
    def project(point):
        return 1.43*normal(normal(point)+[0,0,1])[:2]
    t=min(1,max(0,(light-.18)/.64))
    w=t*t*(3-2*t)
    return np.array([[(1-w)*project(p+d*axis)+w*project(p) for p in pos] for d in (.5,-.5)]),w


def solve(exe):
    signals=np.array([[x,-.29,t,.4,yaw] for x in [-1.4,0.,.7,1.4]
                      for yaw in [-20.,-7.,0.,13.,20.] for t in np.linspace(0,1,13)])
    rays=geometry(exe,signals)
    assert np.array_equal(rays,geometry(exe,signals,'interpret'))
    worst=0.
    for signal,packet in zip(signals,rays,strict=True):
        target,w=reference(signal)
        xy,_,_=centres(signal,packet,w)
        worst=max(worst,float(np.max(abs(xy-target))))
        if not w:
            assert np.array_equal(xy,packet[...,:2])
        if w==1:
            assert np.allclose(xy[0],xy[1],rtol=0,atol=1e-12)
    assert worst<3e-7,worst
    return dict(packets=len(rays),centres=len(rays)*4,max_error_iris_radii=worst)


def sample(exe):
    # Pixel-centred UV grid. Each eye is 44 px wide. Separate light
    # sources across the two sides of the pupil for peak counting.
    grid=np.mgrid[1:80:2,1:160:2][::-1].transpose(1,2,0).astype('f')
    rig={'eyes':[[40,40,22,13,0],[120,40,22,13,0]]}
    style={'eyes':[[40,40,10],[120,40,10]],'pigment':[.25,.18,.16]}
    row=np.zeros(9)
    blank=np.full((80,160,3),.012,'f')
    steps=np.unique(np.r_[np.linspace(.18,.82,33),.179999,.180001,.819999,.820001])
    signals=np.array([[.86,-.24,t,.4,yaw] for yaw in [-20,0,20] for t in steps])
    packets=geometry(exe,signals)
    peak_count=0
    endpoint=0.
    for s,r in zip(signals,packets,strict=True):
        def render(closure):
            row[8]=closure
            img=blank.copy()
            glints(img,grid,rig,style,row,s,r)
            return img
        assert np.array_equal(render(.86),blank)
        im=render(0)
        assert np.isfinite(im).all() and im.min()>=0 and im.max()<=1
        if s[2]>=.82:
            other=blank.copy()
            lens(other,grid,rig,style,[0,0],row,s)
            assert np.array_equal(im,other)
        if s[2]==.82:
            other=blank.copy()
            lateral(other,grid,rig,style,row,s,r,1.)
            endpoint=max(endpoint,float(abs(im-other).max()))
        for x in (40,120):
            red=im[30:50,x+1:x+14,0]
            peaks=(red==cv2.dilate(red,np.ones((3,3),'uint8')))&(red>.09)
            components=cv2.connectedComponents(peaks.astype('uint8'))[0]-1
            assert components==1,('expected one visible warm reflection',x,s,components)
            peak_count+=1
    assert endpoint<1e-5,endpoint
    return dict(closures=len(signals),warm_peaks=peak_count,bright_endpoint_delta=endpoint)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    exe=parser.parse_args().exe.resolve(strict=True)
    print(json.dumps({**solve(exe),**sample(exe)}))
