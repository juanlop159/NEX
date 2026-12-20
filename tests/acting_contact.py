"""Closed/open articulation on the VM and interpreter, with no weight files."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from performance import program
from contact import phrasing
from counterpose import mask


def run(exe):
    # Independent cell coordinates for the 64 x 64 SD latent grid.
    for x,y,r,t in ((254.,260.,32.,0.),(238.5,311.,56.,-.27),(330.,232.,29.,.22)):
        yy,xx=np.mgrid[4:512:8,4:512:8]
        c,s=np.cos(t),np.sin(t)
        u=(xx-x)*c+(yy-y)*s
        v=(yy-y)*c-(xx-x)*s
        d=(u/(1.76*r))**2+((v-.26*r)/(.865*r))**2
        f=np.clip((1-d)/.49,0,1)
        w=mask(exe,[x,y,r,t])
        assert np.array_equal(w,mask(exe,[x,y,r,t],'interpret'))
        assert np.allclose(w[...,0],3*f**2-2*f**3,rtol=0,atol=1e-6)
        assert (w[...,0][d>=1]==0).all() and (w[...,0][d<=.51]==1).all()
    lines=['der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto',
           'izq16 sonrie der15 duda frente calma piano gesto','front calm pad act',
           'front smile pad act']
    paths=[]
    for line in lines:
        spec=program(exe,line)[0]
        z,pull=phrasing(exe,spec)
        assert np.allclose((z,pull),phrasing(exe,spec,'interpret'),rtol=0,atol=1e-10)
        if line==lines[0]:
            assert pull[130]==-1 and not pull[:99].any() and not pull[182:].any()
            mirror=program(exe,line.replace('izq15','der15'))[0]
            assert np.array_equal(phrasing(exe,mirror)[1],-pull)
        else:
            assert not pull.any()
        paths.append(z)
    long,follow,still,hold=paths
    assert len(long)==280 and not long[:214].any() and (long[238:]==1).all()
    assert np.all(np.diff(long)>=0) and np.max(np.diff(long))<.076
    assert np.array_equal(np.flatnonzero(follow==1),np.arange(23,31))
    assert not follow[50:].any() and not still.any() and (hold[28:]==1).all()
    for c in ([.5,.1,2,3,.8], [0,1,2,10,.4], [0,1,2,3,1.1]):
        try:
            phrasing(exe,dict(cues=[[*c[:4],0,0,0,c[4],0]],intervals=160,fps=20))
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('accepted invalid clock')
    return dict(masks=3,lines=len(lines),rejected=3,longest=len(long),
                peak_step=float(np.diff(long).max()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe',type=Path)
    if not __debug__:
        p.error('enable assertions')
    print(json.dumps(run(p.parse_args().exe.resolve())))
