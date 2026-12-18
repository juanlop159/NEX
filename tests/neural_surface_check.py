"""Offline 3D head checks. No checkpoints, network or visual observer required."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'tools/neural')]
from brief import expand
from head_turn import displacement, project
from motion import parse_motion
from surface import SurfaceGuide, previous_map, rig


def rejected(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError('expected rejection')


def main(exe,tmp):
    job = expand({'motion':'surface'})
    for key,bad in [('history',.501),('history',False),('relief',-1),('relief',float('nan')),('x',1)]:
        invalid = deepcopy(job)
        invalid['surface'][key] = bad
        rejected(parse_motion,invalid)
    rejected(parse_motion,dict(expand({'motion':'profile'}),surface=job['surface']))
    for arc in ([-40,85],[32,27],[12,48],[-61,-85]):
        rejected(parse_motion,expand({'motion':'surface','turn':arc}))
    for k in ('head','surface'):
        invalid = deepcopy(job)
        invalid.pop(k)
        if k=='head':
            rejected(parse_motion,invalid)
        else:
            parse_motion(invalid)  # original single-source mode
    fields = []
    for sign in (-1,1):
        turn = [224,241,101,sign*45,sign*90]
        d = expand({'motion':'surface','turn':turn})
        a = parse_motion(d)
        a.nex = exe
        head = d['head']
        base,_ = project(a,tmp,head,0)
        final,proof = project(a,tmp,head,1)
        delta = displacement(base,final,head)
        field,_ = rig(a,tmp,head,proof['yaw'],1,delta)
        assert field.shape==(128,112,5)
        assert np.isfinite(field).all()
        assert (np.diff(field[:,:,0],axis=1)+4>2.5999).all()
        assert (field[:,:,1:]>=0).all() and (field[:,:,1:]<=1).all()
        assert field[:,:,4].max()>.9 and (field[:,:,3]>0).any()
        assert np.max(field[:,:,2][field[:,:,4]>.9])<=.1
        assert (field[:,:,3]<=field[:,:,2]+1e-6).all()
        fields.append(field)
    expected = fields[1][:,::-1].copy()
    expected[:,:,0]*=-1
    np.testing.assert_allclose(fields[0],expected,atol=.0001,rtol=0)
    grid = np.zeros((16,16,5),dtype='f')
    grid[:,:,2]=1
    moved = grid.copy()
    moved[:,:,0]=4
    link = previous_map(grid,moved)
    assert np.all(link[:,:-1,0]==4) and np.all(link[:,:,1]==1)
    moved[:,4,0]=-40
    rejected(previous_map,moved,grid)
    # Neither the anchor nor the previous frame may inject texture into
    # a fully hidden area, including when both activations have high values.
    guide = SurfaceGuide(.85,False)
    anchor = np.ones((32,32,4),dtype='f')
    guide.mix(anchor)
    invisible = grid.copy()
    invisible[:,:,2]=0
    guide.maps.append((invisible,previous_map(grid,invisible),.5))
    assert not guide.mix(anchor*0).any()
    print('PASS left/right reflection, occluded eye, stretch, previous correspondences and invalid poses')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory() as td:
        main(Path(sys.argv[1]).resolve(),Path(td))
