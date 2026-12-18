"""Rigid link lengths, localized feature edits and paired assistant requests."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'tools/neural')]
from acuity import AcuityGuide
from brief import encode, expand, series
from digit import inverse, skeleton
from motion import parse_motion
from pack_motion import pack, pack_series


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('invalid request accepted')


def check_kinematics(nex,tmp):
    job = expand({'motion':'index'})
    parse_motion(job)
    for field,bad in [('bend',[0,0,0]),('bend',[10,40,21]),('bend',[30,False,20]),
                      ('name','T'),('spread',15),('radius',4),('points',[[0,0]]*4),
                      ('points',[[201,314],[204,273],[207,246],[201,314]])]:
        reject(parse_motion,{**job,'digit':{**job['digit'],field:bad}})
    reject(parse_motion,{k:v for k,v in job.items() if k!='joint'})
    spec = job['digit']
    src = np.array(spec['points'])
    lengths = np.linalg.norm(np.diff(src,axis=0),axis=1)
    for angle in (-14,0,14):
        z = -1
        for t in (0,.25,.5,.75,1):
            xyz,_ = skeleton(nex,tmp,dict(spec,spread=angle),t)
            np.testing.assert_allclose(xyz[0],[*src[0],0],atol=1e-12,rtol=0)
            delta = np.diff(xyz,axis=0)
            np.testing.assert_allclose(np.linalg.norm(delta,axis=1),lengths,rtol=0,atol=1e-11)
            radians = np.deg2rad(t*np.cumsum(spec['bend']))
            np.testing.assert_allclose(delta[:,2],lengths*np.sin(radians),rtol=0,atol=1e-11)
            assert xyz[-1,2]>z
            z = xyz[-1,2]
            xy = np.vstack((xyz[:,:2],[1,1],[510,510]))
            back = inverse(xy,src,xyz[:,:2],spec['radius'])
            np.testing.assert_allclose(xy[:4]+back[:4],src,rtol=0,atol=1e-11)
            assert not back[4:].any()
            if not t:
                np.testing.assert_array_equal(xyz[:,:2],src)
            if t and angle:
                assert np.sign(xyz[-1,0]-src[-1,0])==np.sign(angle)
    print('PASS 15 finger poses, lengths, flexion, direction, inverse and remote samples')


def check_eyes():
    job = expand({'motion':'eyes'})
    parse_motion(job)
    for bad in (0,False,1.2,'1',float('nan')):
        reject(parse_motion,dict(job,acuity=bad))
    reject(parse_motion,{k:v for k,v in job.items() if k!='surface'})
    field = np.random.default_rng(72).normal(size=(32,32,4)).astype('f')
    flow = np.zeros((16,16,5),dtype='f')
    link = np.zeros((16,16,2),dtype='f')
    def apply(values):
        guide = AcuityGuide(.54,False)
        guide.strength = .65
        assert guide.mix(values) is values
        guide.maps.append((flow,link,.1))
        return guide.mix(values)
    flow[:,:,3]=1
    np.testing.assert_array_equal(apply(field),field)  # occluded
    flow[:,8:,2]=1
    out = apply(field)
    assert np.any(out[:,18:]!=field[:,18:])
    np.testing.assert_array_equal(out[:,:15],field[:,:15])
    flat = np.ones_like(field)
    np.testing.assert_array_equal(apply(flat),flat)
    assert np.isfinite(out).all()
    print('PASS occlusion, flat features, spatial support and invalid requests')


def check_compact(tokens):
    if tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        def count(obj):
            return len(enc.encode_ordinary(encode(obj)))
    for name in ('eye-takes','finger-takes','session'):
        if name=='session':
            req = dict(motion='eyes',scene='{}, closeup photograph of an adult violinist in a rehearsal studio, daylight',
                       poses=['three-quarter view','left profile'],
                       takes={'seed':[71,72,73,74],'acuity':[.1,.3,.5,.7],'surface.history':[.25,.2,.15,.1]})
        else:
            req = json.loads((ROOT/f'examples/brief/{name}.json').read_bytes())
        jobs = series(req)
        before = deepcopy(jobs)
        small = pack_series(req['motion'],jobs)
        assert encode(series(small))==encode(before)==encode(jobs)
        assert len(jobs)==len(req['takes']['acuity' if 'acuity' in req['takes'] else 'digit.radius'])
        if tokens:
            singles = sum(count(pack(req['motion'],j)) for j in jobs)
            assert count(small)<singles
            print(encode(dict(example=name,encoding=enc.name,expanded=sum(map(count,jobs)),
                              singles=singles,paired=count(small),packed=small)))
    one = series(dict(motion='eyes',vary={'seed':[74,75]}))
    assert encode(series(pack_series('eyes',one)))==encode(one)
    reject(pack_series,'eyes',[one[0],one[0]])
    reject(pack_series,'eyes',[one[0],expand({'motion':'index'})])
    for bad in ({},{'seed':[1,2]},{'seed':[1,2],'acuity':[.2,.3,.4]},
                {'seed':[1,1],'acuity':[.4,.4]},{'seed':[1,False],'acuity':[.3,.4]},
                {'seed':[1]*5,'acuity':[.1,.2,.3,.4,.5]}):
        reject(series,dict(motion='eyes',takes=bad))
    pair = {'seed':[1,2],'acuity':[.2,.3]}
    reject(series,dict(motion='eyes',takes=pair,set={'seed':7}))
    reject(series,dict(motion='eyes',takes=pair,vary={'seed':[1,2]}))
    reject(series,dict(image='open',takes=pair))
    print('PASS paired jobs, exact round trips, single-axis fallback and invalid batches')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',action='store_true')
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        check_kinematics(args.nex.resolve(),tmp)
    check_eyes()
    check_compact(args.tokens)
