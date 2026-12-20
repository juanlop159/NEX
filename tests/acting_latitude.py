"""Direction, shoulder and partial iris controls. No weights required."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acting_movie import ROOT
from glints import glints
from performance import compile_take,geometry,latitude,program


def schedule(exe):
    base='izq15 duda der12 alerta frente calma pad'
    alias='left15 doubt right12 alert front calm pad vivo'
    spec=program(exe,alias)
    assert spec==program(exe,base+' vivo','interpret') and spec[0]['blinks']==[54,91,132]
    lines=[base,'frente calma piano','left10 alertx3 right12 alert pad long',
           'frente alertax2 der7 duda izq8 alerta cuerdas largo']
    for n in range(1,8):
        lines.append('front alert '*n+'pad'+(' long' if n>4 else ''))
    changed=0
    for raw in lines:
        line=raw+' vivo'
        assert program(exe,line)==program(exe,line,'interpret')
        plan,a,b,c,d=compile_take(exe,raw,-1,85,True)
        edit,x,y,z,w=compile_take(exe,line,-1,85,True)
        assert plan==dict(edit,line=raw) and d==w and np.array_equal(c,z)
        assert np.array_equal(np.delete(b,8,1),np.delete(y,8,1))
        assert a==dict(x,blinks=a['blinks'])
        assert len(a['blinks'])==len(x['blinks']) and np.all(np.diff(x['blinks'])>=8)
        assert all(y[k,8]==1 for k in x['blinks'])
        changed+=int(a['blinks']!=x['blinks'])
        for cue in a['cues']:
            if cue[6]==.85:
                start=round(20*cue[1])
                end=min(start+10,round(20*cue[2]))
                assert not y[start-3:end+3,8].any()
    assert changed>=2
    for tail in (' vivo vivo',' vivo largo',' vivo x2',' vive'):
        try:
            program(exe,base+tail)
        except ValueError:
            continue
        raise AssertionError(tail)
    return dict(directions=len(lines),retimed=changed,refused=4)


def highlight():
    shape=(32,64)
    uv=np.mgrid[1:64:2,1:128:2][::-1].transpose(1,2,0).astype('f')
    levels=np.linspace(.01,2.4,128,dtype='f')
    color=np.array([1,.48,.173],dtype='f')
    ramp=np.tile(levels[None,:,None]*color,(64,1,1))
    for coverage in (0.,.5,1.):
        scene=ramp.copy()
        latitude(scene,SimpleNamespace(face=np.full(shape,coverage,'f')),uv)
        assert np.isfinite(scene).all() and np.all(np.diff(scene[3,:,0])>0)
        assert np.array_equal(scene[:,levels<=.72],ramp[:,levels<=.72])
        assert np.max(np.abs(scene-scene[:,:,:1]*color))<1e-6
        if coverage==0:
            assert np.array_equal(scene,ramp)
    assert .92<scene.max()<.99
    return float(scene.max())


def aperture(exe):
    uv=np.mgrid[1:80:2,1:160:2][::-1].transpose(1,2,0).astype('f')
    rig={'eyes':[[40,40,22,13,0],[120,40,22,13,0]]}
    style={'eyes':[[40,40,10],[120,40,10]],'pigment':[.25,.18,.16]}
    blank=np.full((80,160,3),.024,'f')
    controls=np.array([[.34,-.24,t,.41,y] for t in (.05,.49,.819999,.82,1.) for y in (-20,0,20)])
    for s,r in zip(controls,geometry(exe,controls),strict=True):
        def render(blink,vivid):
            row=np.zeros(10)
            row[8]=blink
            a=blank.copy()
            glints(a,uv,rig,style,row,s,r,vivid)
            return a
        assert np.array_equal(render(0,True),render(0,False))
        assert np.array_equal(render(.86,True),blank)
        assert np.array_equal(render(1,True),blank)
        assert np.max(abs(render(.85999,True)-blank))<1e-6
        a=render(.52,True)
        b=render(.52,False)
        # No light above the descending lid. Compare the same portion
        # of each visible iris at a fixed source elevation and yaw.
        assert np.array_equal(a[:39],blank[:39])
        for x in (40,120):
            region=np.s_[41:48,x-7:x+8,:]
            assert np.std(a[region])>np.std(b[region])
    return len(controls)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve()
    print(json.dumps(dict(**schedule(exe),peak=highlight(),partial=aperture(exe))))
