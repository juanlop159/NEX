"""Test the jaw's lateral influence and the held-out collar measurement on Luz."""
import argparse
import json
from pathlib import Path
import numpy as np

from lumen_jaw import rig
from lumen_eyes import HERE,digest
from lumen_rgb import receipt,raw
from chart import content
from jaw import influence,weights,CenteredJaw


def geometry(exe):
    arc=influence(exe)
    assert np.array_equal(arc,influence(exe,'interpret'))
    assert np.array_equal(arc,arc[::-1])
    u=np.abs(np.sin(np.arange(-160,161)*.015))
    t=np.clip((u-.27)/.54,0,1)
    np.testing.assert_allclose(arc,1-3*t*t+2*t**3,rtol=0,atol=1e-14)
    plates=sorted((HERE/'vera/cast').glob('plate-*/plate.json'))
    assert len(plates)==2
    for plate in plates:
        mesh,lip=rig(exe,plate)
        for amount in [0,35,100]:
            gain=weights(exe,lip,mesh.gain,amount)
            model=CenteredJaw(mesh,gain,arc)
            assert np.array_equal(model.gain,mesh.gain)
            for angle in [-39,0,31]:
                x,z,_,_=model.rotate(angle)
                old=mesh.rotate(angle)
                for now,was in zip((x,z),old):
                    if amount==0 or angle==0:
                        assert np.array_equal(now,was)
                    assert np.array_equal(now[:,u>=.81],was[:,u>=.81])
                    assert np.array_equal(now[mesh.py<=lip+.20],was[mesh.py<=lip+.20])
                np.testing.assert_allclose(x*x+z*z,mesh.x**2+mesh.z**2,atol=1e-14,rtol=0)
                y=(mesh.py>lip+.20)&(mesh.py<=lip+.69)
                target=np.deg2rad(angle)*gain[y,None]
                center=mesh.x[y]*np.cos(target)+mesh.z[y]*np.sin(target)
                np.testing.assert_allclose(x[y][:,u<=.27],center[:,u<=.27],atol=1e-14,rtol=0)
    print('PASS collar influence, 321 meridians on 2 engines and 18 rotations')


def features(rgb):
    region=rgb.astype(float)
    edge=region[300,165:270]@[.2126,.7152,.0722]
    e=region[265,192:276]
    return int(np.flatnonzero(edge>68)[-1])+165,int(np.argmax(e[:,1]-e[:,0]))+192


def film(exe,scene,regular,corrected):
    source=scene/'turn'
    inputs=[source,regular/'final',corrected/'final']
    docs=[receipt(p) for p in inputs]
    assert docs[0]['identity']['take']['job']['pair']==['luz','eli']
    assert docs[2]['identity']['arc']==content(influence(exe).tolist())
    for d in docs[1:]:
        assert d['identity']['original']==digest(scene/'scene/control/result.json')
    assert 'arc' not in docs[1]['identity']
    changes=[]
    for k in (57,156,189):
        a,b,c=[features(raw(p,d,k)) for p,d in zip(inputs,docs)]
        # This probe is specific to the amber collar and earring in this shot.
        assert b[0]-a[0]>20 and abs(b[1]-a[1])>=8,(k,a,b)
        assert abs(c[0]-a[0])<=2 and abs(c[1]-a[1])<=2,(k,a,c)
        changes.append(dict(tick=k,source=a,full=b,limited=c))
    print(json.dumps(changes,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--luz',nargs=3,type=Path,metavar=('SET','FULL','LIMITED'))
    a=p.parse_args()
    exe=a.nex.resolve()
    geometry(exe)
    if a.luz:
        film(exe,*a.luz)
