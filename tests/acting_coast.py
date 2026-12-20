"""Check wave dispersion, direction, absolute timing, masking and camera geometry."""
import argparse
import json
from pathlib import Path

import numpy as np

from acting_movie import ROOT
from coast import Beacon,spectrum


def run(exe):
    clock=np.linspace(0,1,280).tolist()
    waves,s=spectrum(exe,clock)
    w,t=spectrum(exe,clock,'interpret')
    assert np.allclose(waves,w,rtol=0,atol=1e-12) and np.allclose(t,s,rtol=0,atol=1e-12)
    assert np.allclose(w[:,2]**2,9.81*np.hypot(w[:,0],w[:,1]),rtol=0,atol=1e-10)
    assert (w[:,0]>0).any() and (w[:,0]<0).any() and w[:,3].sum()<.4
    assert np.allclose(s[:,2],.046+.954*np.array(clock)**3,rtol=0,atol=1e-12)
    assert np.array_equal(np.argmax(s[:,2]),279)
    base=np.full((504,896,3),.05,'f')
    grey=np.full((512,512),145,'f')
    grey[220:270,120:230]=12
    bad=0
    camera=dict(left=384,x=-32,span=512,top=4)
    lamp=[360,70,161,198,320]
    for values in ([360,170,160,210,320],[360,71,158,162,420],[360,60,160,200,230],
                   [22,60,160,200,345],[360,60,160,216,520],[360,60]):
        try:
            Beacon(base,camera,values,grey,w,t)
        except ValueError:
            bad+=1
        else:
            raise AssertionError(values)
    samples=[]
    for scene in (camera,dict(left=0,x=416,span=640,top=66)):
        anchor=lamp if scene is camera else [199,122,161,198,320]
        beam=Beacon(base,scene,anchor,grey,w,t)
        first=beam.paint(217)
        early=beam.paint(5)
        assert np.array_equal(first,beam.paint(217)) and np.isfinite(first).all()
        assert early.min()>=0 and np.abs(first-early).max()>.3
        assert np.array_equal(first[450:],base[450:])
        if scene is camera:
            assert np.array_equal(first[227:251,531:580],base[227:251,531:580])
        samples.append(beam.info['pixels'])
    assert (base==np.float32(.05)).all()
    print(json.dumps(dict(engines=2,modes=len(w),samples=samples,rejected=bad)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    run(parser.parse_args().nex.resolve())
