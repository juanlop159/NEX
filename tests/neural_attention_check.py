"""Weight-free cross-check of timing, surface projection and independent pose sampling."""
import copy
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from attention import coordinates,register,score,sphere,validate
from portrait_cast import manifest
from portrait_take import activate
from portrait_review import locate


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError(f'{f.__name__} should have rejected the input')


def main(nex):
    spec = manifest(HERE/'performances/return.json')
    rows = score(nex,spec)
    assert rows.shape==(321,10)
    assert np.flatnonzero(rows[:,8]==1).tolist()==spec['blinks']
    assert rows[12,0]<0 and rows[12,7]==0 and rows[35,7]==-4.5
    assert rows[80,3]>rows[80,4]>0 and rows[80,5]>rows[80,6]
    assert np.all(rows[[0,-1]]==0)
    for bad in [dict(intervals=960),dict(intervals=3),dict(fps=True),dict(still=1),
                dict(fps=19),dict(blinks=[1]),dict(blinks=[21,22]),dict(blinks=[319]),
                dict(blinks=[16.5]),dict(cues=[]),dict(eyes=1),dict(still=True)]:
        reject(score,nex,dict(spec,**bad))
    for index,v in [(0,-1),(1,.57),(2,4),(3,4),(4,14.1),(5,-8),(6,2),(7,-1),(8,9),(4,float('nan'))]:
        edit = copy.deepcopy(spec)
        edit['cues'][0][index]=v
        reject(score,nex,edit)
    print('PASS NEX timing, absolute clock, four blink peaks, delays and 22 input refusals')
    # Test inverse globe against a forward 3D rotation, away from the limb.
    x,y = np.array([-.25,.12,.34]),np.array([.18,-.23,.21])
    z = np.sqrt(1.14**2-x*x-y*y)
    a,b = np.deg2rad([13,-6])
    u = x*np.cos(a)+z*np.sin(a)
    v = y*np.cos(b)+(z*np.cos(a)-x*np.sin(a))*np.sin(b)
    np.testing.assert_allclose(sphere(u,v,13,-6,1.14),[x,y],rtol=0,atol=1e-14)
    rng = np.random.default_rng(1024)
    field = rng.normal(size=(256,256,3)).astype('f')
    closed = rng.normal(size=field.shape).astype('f')
    for name in ('iris','sienna','cedar'):
        rig = manifest(HERE/'portraits'/(name+'-rig.json'))
        validate(rig)
        reject(register,{'faces':[]},rig['job'])
        reject(register,{'faces':[{},{}]},rig['job'])
        reject(validate,dict(rig,eyes=rig['eyes'][::-1]))
        reject(validate,dict(rig,mouth=[40,65,30,0]))
        reject(validate,dict(rig,nose=[1,2]))
        def draw(i,control=False):
            return activate(rig,rows[i],False,control,field,closed)
        np.testing.assert_array_equal(draw(0),field)
        first = draw(106)
        assert not np.array_equal(first,field)
        draw(211)
        np.testing.assert_array_equal(first,draw(106))
        np.testing.assert_array_equal(draw(320),field)
        reject(activate,rig,rows[49],False,False,field,None)
        for cx,cy,r,h,_ in rig['eyes']:
            x,y = np.array([cx],dtype='f'),np.array([cy],dtype='f')
            dx,dy,_,_,blink = coordinates(x,y,rig,rows[106])
            assert dy>cy and not blink.any()
            assert coordinates(x,y,rig,rows[49])[-1]>.99
            u,v,*_ = coordinates(x,y,rig,rows[106],True)
            np.testing.assert_array_equal(u,x)
            np.testing.assert_array_equal(v,y)
    print('PASS binocular 3D rotation, actor validation, no feedback, counterpose and neutral return')
    a = rng.normal(size=(120,120)).astype('f')
    b = np.roll(a,(-6,3),axis=(0,1))
    assert locate(a,b,60,60,12,12,9,9)==[3.,-6.]
    print('PASS independent patch direction and metric scale')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    main(Path(sys.argv[1]))
