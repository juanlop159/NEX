"""Independent time-domain and silhouette controls for opt-in outer hair."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np

from acting_movie import ROOT
from transport import locks, cascade


def exact(turns):
    # Affine state advance. Each substep interpolates the anchor, then
    # updates the upper guide before its child. Last column is the input.
    eye=np.eye(5)
    x,v,y,w,u=eye
    v=v+(784*(u-x)-47.6*v)/120
    x=x+v/120
    w=w+(576*(x-y)-43.2*w)/120
    y=y+w/120
    A=np.stack((x,v,y,w,u))
    s=np.zeros(5)
    old=0.
    result=[]
    for deg in turns:
        new=np.clip(.107*(np.sin(np.radians(deg))-np.sin(np.radians(turns[0]))),-.06,.06)
        for anchor in np.linspace(old,new,7)[1:]:
            s[-1]=anchor
            s=A@s
        result.append(s[[0,2]])
        old=new
    f=np.minimum(1,np.arange(len(turns)-1,-1,-1)/6)
    return np.array(result)*(f*f*(3-2*f))[:,None]


def test(exe):
    peak=0.
    for turns in (np.full(7,20.),np.linspace(-20,20,961),np.tile([20.,-20.],80),
                  np.r_[np.zeros(5),np.full(30,15.),np.zeros(30)], 20*np.sin(np.arange(281)*.12)):
        a=cascade(exe,turns)
        b=cascade(exe,turns,'interpret')
        np.testing.assert_array_equal(a,b)
        ref=exact(turns)
        np.testing.assert_allclose(a,ref,rtol=0,atol=1e-12)
        peak=max(peak,float(np.max(abs(a-ref))))
        assert not a[[0,-1]].any() and np.max(abs(a))<=.064
        if len(turns)==7:
            assert not a.any()
        if len(turns)==65:
            difference=np.diff(a,axis=0)
            assert difference[:,1].argmax()>difference[:,0].argmax()
            assert abs(a[33,1]-.107*np.sin(np.radians(15)))<1e-8
    bad=[[],[0,0],[0,21,0],[0,-20.001,0],[0]*962]
    with tempfile.TemporaryDirectory() as t:
        for turns in bad:
            (Path(t)/'turns.json').write_text(json.dumps(turns))
            for mode in ('run','interpret'):
                p=subprocess.run([exe,mode,ROOT/'tools/acting/cascade.nex'],cwd=t,capture_output=True,timeout=30)
                assert p.returncode and not p.stdout
    y,x=np.mgrid[1:512:2,1:512:2].astype('f')
    u,v=(x-256)/90,(y-180)/90
    def field(alpha):
        return locks(x,y,u,v,90,np.repeat(np.repeat(alpha,2,0),2,1).astype('f'))
    for empty in (abs(u)<1.1, v>1.35, np.full_like(u,.13), np.zeros_like(u)):
        assert not field(empty).any()
    bridge=(abs(u)<1.1)|((abs(u)<2.1)&(v<.55))|(v>1.55)
    coat=field(bridge)
    assert coat[0].max()>.8
    leaked=np.count_nonzero(coat[1,(v>1.75)&(v<2.3)&(u>1.42)]>.1)
    assert not coat[:,v>1.6].any(),('detached coat',leaked)
    one=field((u>0)&(u<2.32)&(v<2.45))
    assert not one[:,(u<1.42)|(v>2.5)].any()
    assert one[0].max()>.95 and one[1].max()>.25
    assert np.max(one.sum(0))<=1.00001
    print(json.dumps(dict(traces=5,engines=2,refusals=2*len(bad),fields=6,max_error=peak)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    test(Path(sys.argv[1]).resolve())
