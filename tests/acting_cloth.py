"""Independent numerical and shape controls for NEX garment recovery."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from acting_movie import ROOT
from cloth import solve,vote


def ramp(x):
    t=max(0.,min(1.,x))
    return 3*t**2-2*t**3


def expected(row):
    pixel,*fabric,sky,params=row.tolist()
    span,rise,ok=params
    if ok!=255:
        return [0]*3
    wall=math.dist(pixel,sky)
    margin=ramp((wall-min(math.dist(pixel,f) for f in fabric)-24)/62)
    support=ramp((wall-64)/70)
    q=ramp((182-span)/32)*ramp((168-rise)/36)
    return [math.floor(255*t+.5) for t in (margin*support*q,margin,support)]


def oracle(exe):
    data=np.random.default_rng(552).integers(0,256,(1027,6,3),dtype=np.uint8)
    data[::2,5,2]=255
    data[1::4,2]=data[1::4,0]
    data[1::4,5,2]=255
    data[1::4,5,:2]=0
    target=np.array([expected(row) for row in data])
    assert np.any(target[:,0]==255) and np.any((target[:,0]>0)&(target[:,0]<255))
    for mode in ('run','interpret'):
        actual=vote(exe,data,mode)
        assert np.array_equal(actual,target),mode
    for bad in (data[:0],data[:1,:4],data.astype(float),np.zeros((32769,6,3),dtype='uint8')):
        try:
            vote(exe,bad)
        except ValueError:
            continue
        raise AssertionError('accepted malformed input')
    return len(data)


def shapes(exe):
    # Include shapes unrelated to the training or production frames.
    eyes=((205,175),(305,175))
    mouth=(255,265)
    sky=[237,213,185]
    n=0
    for color in ([13,43,84],[125,4,183],[12,18,15]):
        rgb=np.full((512,512,3),sky,dtype='uint8')
        a=np.zeros((512,512),'f')
        rgb[80:,80:432]=color
        a[80:,80:432]=1
        assert not solve(exe,rgb,a,eyes,mouth).any()
        # Lost fabric, including a gap continuing to the lower edge.
        a[410:452,140:164]=0
        a[477:,300:322]=.03
        expected=np.zeros_like(a,dtype='uint8')
        expected[410:452,140:164]=255
        expected[477:,300:322]=255
        # Real aperture with exterior colour, animated area, shallow
        # translucency, an unanchored cut and a large open space.
        rgb[410:451,245:267]=sky
        a[410:451,245:267]=0
        a[300:351,190:200]=0
        a[456:489,195:220]=.72
        a[398:,400:]=0
        a[383:395,102:182]=0
        a[403,353]=0
        field=solve(exe,rgb,a,eyes,mouth)
        assert np.array_equal(field,expected),int((field!=expected).sum())
        mirrored=solve(exe,rgb[:,::-1].copy(),a[:,::-1].copy(),eyes,mouth)
        assert np.array_equal(mirrored[:,::-1],field)
        assert not solve(exe,np.full_like(rgb,56),a,eyes,mouth).any()
        n+=2
    return n


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    exe=parser.parse_args().exe.resolve(strict=True)
    print(json.dumps(dict(packets=oracle(exe),engines=2,mirrored_scenes=shapes(exe))))
