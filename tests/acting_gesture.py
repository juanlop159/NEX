"""Exercise NEX expression curves and local deformation without models."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from performance import compile_take,program
from gesture import displacement,enabled,gaze,motion


def schedule(exe):
    tracks=[]
    for line,alias,n in (
        ('izq15 duda der12 alerta frente calma pad','left15 doubt right12 alert front calm pad',160),
        ('der15 duda izq12 alerta frente calma pad','right15 doubt left12 alert front calm pad',160),
        ('izq18 duda der16 sonriex2 frente calma piano largo',
         'left18 doubt right16 smilex2 front calm piano long',280)):
        live=line+' vivo'
        acted=line+' gesto'
        assert not enabled(live) and enabled(acted) and enabled(alias+' act')
        assert program(exe,acted)==program(exe,alias+' act','interpret')==program(exe,live)
        old=compile_take(exe,live,1,2654,True)
        plan,spec,rows,signals,cue=compile_take(exe,acted,1,2654,True)
        assert plan==dict(old[0],line=acted) and spec==old[1] and cue==old[4]
        assert np.array_equal(rows,old[2]) and np.array_equal(signals,old[3])
        p=motion(exe,spec)
        assert np.allclose(p,motion(exe,spec,'interpret'),atol=1e-10,rtol=0)
        assert p.shape==(n,7) and not p[0].any()
        assert p[3,0]*plan['turns'][0]>0 and signals[3,4]==0
        assert abs(p[3,0])>=5 and not p[3,1:].any()
        assert np.allclose(p[-1],[0,.092,.092,.047,.047,-.041,0])
        assert np.max(abs(np.diff(p[:,1:],axis=0)))<.07
        tracks.append(p)
    left,right,long=tracks
    assert np.allclose(left[:,1:],right[:,[2,1,4,3,5,6]])
    assert np.allclose(left[:,0],-right[:,0])
    assert left[23,1]>.27 and left[23,2]<0 and left[23,3]>0>left[23,4]
    assert left[76,1]>.13 and left[76,2]>.13 and left[76,5]<-.07
    assert long[98,3]<0<long[98,4]
    for extra in ('gesto gesto','vivo act','gesto largo','act vivo','gestos'):
        try:
            program(exe,'frente calma pad '+extra)
        except ValueError:
            continue
        raise AssertionError(extra)
    return tracks


def surface(tracks):
    eyes=[[46.,68.,20.,8.,.15],[114.,68.,20.,8.,-.15]]
    rig=dict(eyes=eyes,mouth=[80.,132.,26.,-.08])
    style=dict(eyes=[[46.,68.,9.],[114.,68.,9.]])
    row=np.zeros(10)
    assert gaze(row,-6.,rig,style)[0]==-6 and not row.any()
    row[8]=.86
    assert np.array_equal(gaze(row,6,rig,style),row)
    row[8]=0
    style['eyes'][0][0]+=16.
    assert gaze(row,6.,rig,style)[0]==0 and gaze(row,-6.,rig,style)[0]<0
    y,x=np.mgrid[-80:180,:160].astype('f')
    uv=np.stack([x,y],axis=-1)
    # A closed mouth must keep its central contact line during the alert.
    # Probe in the rolled reference frame so a vertical-only fix won't pass.
    u,v=np.meshgrid(np.linspace(-.54,.54,30),np.linspace(-.06,.16,12))
    c,s=np.cos(-.08),np.sin(-.08)
    seal=np.stack([80+26*(u*c-v*s),132+26*(v*c+u*s)],axis=-1)
    for p in (tracks[0][23],tracks[1][23],tracks[0][76],tracks[0][-1]):
        assert np.array_equal(displacement(seal,rig,[.72,1.25],p),seal)
        corners=np.array([[58.,134.],[102.,130.],[80.,145.]])
        assert np.max(abs(displacement(corners,rig,[.72,1.25],p)-corners))>.2
    minimum=1.
    for p in np.unique(np.concatenate(tracks)[:,1:],axis=0):
        moved=displacement(uv,rig,[.72,1.25],np.r_[0,p])
        assert np.array_equal(moved[[0,-1]],uv[[0,-1]])
        assert np.array_equal(moved[146:151],uv[146:151])
        a,b=np.gradient(moved,axis=(0,1))
        det=b[...,0]*a[...,1]-b[...,1]*a[...,0]
        assert np.isfinite(det).all() and det.min()>0
        minimum=min(minimum,float(det.min()))
    return minimum


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    args=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    tracks=schedule(args.nex.resolve())
    print(json.dumps(dict(ticks=list(map(len,tracks)),min_sampled_det=surface(tracks))))
