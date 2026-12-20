"""Closed-form check of the reciprocal exposure clock on both NEX engines."""
import argparse
import json
from pathlib import Path

import numpy as np

from acting_movie import sha
from splice import exposure


def test(exe):
    peak=0.
    pairs=[[[0]*3,[1]*3],[[.18]*3,[.18]*3],[[.36,.2,.17],[.58,.35,.3]],
           [[.1,.18,.4],[.4,.12,.11]],[[.3,.15,.1],[.29,.16,.11]]]
    for pair in pairs:
        a,b=np.asarray(pair)+.008
        y=[.2126,.7152,.0722]
        ratio=np.log((b@y)/(a@y))
        t=min(abs(ratio)/.30,1.)
        color=.28+.27*t
        delta=(.37+.09*t)*((1-color)*ratio+color*np.log(b/a))
        expected=np.exp(np.outer(np.cos(np.linspace(0,np.pi/2,11))**2,
                                np.clip(np.r_[delta,-delta],-.44,.44)))
        for mode in ('run','interpret'):
            result=exposure(exe,pair,mode)
            err=float(abs(expected-result).max())
            peak=max(peak,err)
            assert err<1e-12 and np.all(abs(np.diff(result,axis=0))<.1)
    return dict(solver=sha(Path(__file__).resolve().parents[1]/'tools/acting/meter.nex'),
                cases=len(pairs),engines=2,error=peak)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe',type=Path)
    if not __debug__:
        p.error('enable assertions')
    print(json.dumps(test(p.parse_args().exe.resolve())))
