"""No checkpoints. Test timing, sampler orientation, reversal and hard occlusions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from depth_keys import read_spec
from parallax import plan
from steady import consensus,coordinates,read_plate,table,transport,visibility


def check(nex):
    w = table(nex)
    u = np.clip((np.arange(256)-6)/30.,0.,1.)
    np.testing.assert_allclose(w,.54*(1-3*u**2+2*u**3),atol=3e-8,rtol=0)
    for args in [('5','5','.54'),('0','129','.4'),('5','20','1')]:
        p = subprocess.run([str(nex.resolve()),'run',str(HERE/'steady.nex'),*args],capture_output=True)
        assert p.returncode!=0 and b'assertion' in p.stderr
    rgb = np.random.default_rng(128).uniform(32,192,(32,32,3)).astype('f')
    on = np.ones(rgb.shape[:2],'f')
    np.testing.assert_array_equal(consensus(rgb,rgb,rgb,on,w),0)
    np.testing.assert_array_equal(consensus(rgb,rgb,rgb+90,on,w),0)
    np.testing.assert_array_equal(consensus(rgb,rgb+2,rgb+5,on*0,w),0)
    a,b = rgb-3,rgb+5
    np.testing.assert_array_equal(consensus(rgb,a,b,on,w),consensus(rgb,b,a,on,w))
    corrected = rgb+consensus(rgb,a,b,on,w)
    assert np.mean(abs(corrected-rgb-1))<.47 and np.max(abs(corrected-rgb))<1
    print('PASS independent NEX curve, 3 refusals, static, discontinuity, reversal and bounded correction')
    spec = read_spec(HERE/'shots/iris.json')
    track = plan(nex,spec)
    y,x = np.indices((448,448),dtype='f')
    chart = np.stack([x,y,x+y],-1)
    for row in (track[0],track[58],track[-1]):
        root = coordinates(row,spec,32)
        z,valid = transport(chart,root,row,spec)
        assert np.array_equal(z,chart) and valid[2:-2,2:-2].all()
        moved,bounds = transport(chart,root,dict(row,pan=row['pan']+4),spec)
        np.testing.assert_allclose(moved[100:180,100:180,:2],chart[100:180,100:180,:2]+[4,0],
                                   atol=.0003,rtol=0)
        assert not bounds[:,-4:].any()
        values = [visibility(np.full(x.shape,i),row,spec,32) for i in (0,80,165,255)]
        assert values[0]==1 and 0<values[1]<1 and values[-2:]==[0,0]
    print('PASS subpixel fixed point, direction, coverage fade and edge exclusion')
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root/'clean').mkdir()
        Image.new('RGB',(448,448)).save(root/'clean'/'fake.png')
        try:
            read_plate(root,dict(file='fake.png',clean='0'*64))
        except ValueError as e:
            assert 'changed' in str(e)
        else:
            raise AssertionError('modified input accepted')
    print('PASS reject altered clean plate')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    check(Path(sys.argv[1]))
