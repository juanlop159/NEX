"""Estimate turn parallax from decoded features, independent of the generator.

This is an optical displacement diagnostic. It cannot recognize a person,
recover the true 3D head angle or distinguish all hair from its background.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def track(original, image, mask):
    corners=cv2.goodFeaturesToTrack(original,160,.008,4,mask=mask.astype('uint8'),blockSize=5)
    if corners is None:
        return dict(selected=0,kept=0,dx=None,dy=None)
    opts=dict(winSize=(15,15),maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.01))
    step,valid,_=cv2.calcOpticalFlowPyrLK(original,image,corners,None,**opts)
    back,ok,_=cv2.calcOpticalFlowPyrLK(image,original,step,None,**opts)
    err=np.linalg.norm((back-corners)[:,0],axis=1)
    keep=(valid[:,0]>0)&(ok[:,0]>0)&(err<=.5)
    count=int(keep.sum())
    data=dict(selected=len(err),kept=count,dx=None,dy=None)
    if count>=6 and count>=len(err)/2:
        shift=(step-corners)[keep,0]
        center=np.median(shift,axis=0)
        mad=np.median(np.abs(shift-center),axis=0)
        data.update(dx=float(center[0]),dy=float(center[1]),mad=mad.tolist())
    return data


def windows(eye,mask):
    cx,cy,d=eye
    y,x=np.indices(mask.shape)
    u=(x-cx)/d
    v=(y-cy)/d
    outer=cv2.distanceTransform((mask>0).astype('uint8'),cv2.DIST_L2,5)
    rim=(outer>0)&(outer<=.24*d)&(abs(u)>1.0)&(v>-.95)&(v<.86)
    return dict(center=(abs(u)<.59)&(v>.24)&(v<1.27)&(outer>0),
                left=rim&(u<0),right=rim&(u>0))


def measure(original,image,regions):
    result={k:track(original,image,m) for k,m in regions.items()}
    dx=[result[k]['dx'] for k in ('center','left','right')]
    result['relative_px']=None if None in dx else dx[0]-(dx[1]+dx[2])/2
    return result


def check():
    rng=np.random.default_rng(8711)
    a=rng.integers(0,256,(512,512),dtype='uint8')
    a=cv2.GaussianBlur(a,(5,5),.9)
    y,x=np.indices(a.shape)
    mask=((x-256)**2+(y-241)**2<160**2)
    areas=windows((256,220,90),mask)
    for amount in (-6,0,7):
        roll=np.roll(a,amount,axis=1)
        same=measure(a,roll,areas)
        for k in areas:
            assert abs(same[k]['dx']-amount)<.05
        assert abs(same['relative_px'])<.05
        middle=np.where(abs(x-256)<82,roll,a)
        different=measure(a,middle,areas)
        assert abs(different['relative_px']-amount)<.05
    blank=np.zeros_like(a)
    assert measure(blank,blank,areas)['relative_px'] is None
    return dict(translations=3,internal_motion=3,abstain=1)


def read(folder,bank):
    def gray(p):
        a=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        assert a is not None and a.shape==(512,512)
        return a
    doc=json.loads((folder/'take/take.json').read_bytes())
    source=bank or folder/'take'
    regions=windows(doc['eye'],gray(source/'component.png'))
    audit=json.loads((folder/'audit.json').read_bytes())
    turn=audit['take']['video']['turn_tick']
    assert turn==doc['cue']+35 and doc['count']==80
    out=dict(requested_degrees=doc['yaw'],tick=turn)
    for stage in ('take','night'):
        def frame(i):
            return gray(folder/stage/f'frame_{i:03}.png')
        first=frame(0)
        out[stage]={key:measure(first,frame(i),regions) for key,i in (('turn',turn),('return',79))}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path,nargs='?')
    p.add_argument('--bank',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if not __debug__ or bool(a.session)==a.self_test or a.self_test and a.bank:
        p.error('supply a session or --self-test with assertions enabled')
    cv2.setNumThreads(1)
    print(json.dumps(check() if a.self_test else read(a.session,a.bank),allow_nan=False))
