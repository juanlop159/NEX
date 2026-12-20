"""Check advisory mouth inspection with local colour samples, no model."""
import json
from pathlib import Path
import runpy

import numpy as np

band=runpy.run_path(str(Path(__file__).resolve().parents[1]/'actua'))['mouth_band']


def check():
    trials=0
    y,x=np.mgrid[0:512,0:512]
    for r,a in ((20.,0.),(45.,-.2),(50.,.27)):
        c,s=np.cos(a),np.sin(a)
        mouth=[270.,220.,r,a]
        u=((x-270)*c+(y-220)*s)/r
        v=((y-220)*c-(x-270)*s)/r
        grid=np.zeros((512,512,3),dtype=np.uint8)
        for width,rgb,expected in ((.22,[255,255,255],False),(.72,[241,164,156],False),
                                   (.7,[229,210,215],True)):
            grid[:]=[122,78,85]
            grid[(abs(u)<width)&(abs(v-.1)<.14)]=rgb
            assert band(grid,mouth) is expected
            trials+=1
        grid[:]=[232,229,228]
        assert not band(grid,mouth)
        trials+=1
    try:
        band(grid,[1,1,35.,0.])
    except ValueError:
        return dict(samples=trials,rejected=1)
    raise AssertionError('crop must not wrap')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    print(json.dumps(check()))
