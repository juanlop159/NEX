"""Unweighted geometry, guardrails and input token comparisons for grouped motion."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'tools/neural')]
from brief import encode, expand, series
from chord import offsets, plan, segment_distance
from motion import parse_motion, validate_batch
from pack_motion import pack, pack_series
from pin import PinnedGuide
from turn_track import match
from width_sensitivity import coverage


def rejected(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('expected rejection')


def example(name):
    return json.loads((ROOT/f'examples/brief/{name}.json').read_bytes())


def hand(nex,tmp):
    job = expand(example('fan-right'))
    parse_motion(job)
    for t in (0,.104,.352,.648,.896,1):
        records = plan(nex,tmp,job,t)
        for d,record in zip(job['hand'],records):
            xyz = np.array(record['xyz'])
            start,finish = d['window']
            u = min(1,max(0,(100*t-start)/(finish-start)))
            assert u==record['phase']
            assert record['name']==d['name']
            relative = np.diff(xyz,axis=0)
            src = np.diff(d['points'],axis=0)
            # Independent scalar reference from the azimuth and 3D lengths.
            expected = []
            flex = 0
            for (x,y),delta in zip(src,d['bend']):
                flex += delta
                azimuth = math.atan2(y,x)+math.radians(u*d['spread'])
                z = math.radians(flex*u)
                r = math.hypot(x,y)
                expected.append([r*math.cos(z)*math.cos(azimuth),
                                 r*math.cos(z)*math.sin(azimuth),r*math.sin(z)])
            np.testing.assert_allclose(relative,expected,rtol=0,atol=1e-10)
        xy = np.array([[[1,1],[500,501],[211,219],[290,281]]],dtype='f')
        a = offsets(xy,job['hand'],records)
        b = offsets(xy,job['hand'][::-1],records[::-1])
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-5)
        assert not a[:,:2].any() and np.isfinite(a).all()
        if t==0:
            assert not a.any()
    assert segment_distance(*np.array([[1,0],[1,2],[0,1],[2,1]]))==0
    assert segment_distance(*np.array([[0,0],[0,5],[2,0],[2,5]]))==2
    for field,bad in [('window',[30,50]),('window',[-1,100]),('window',[0,101]),
                      ('name','I'),('radius',True),('bend',[25,35,25]),('bad',1)]:
        invalid = deepcopy(job)
        invalid['hand'][0][field] = bad
        rejected(parse_motion,invalid)
    rejected(parse_motion,dict(job,hand=job['hand'][:4]))
    rejected(parse_motion,dict(job,digit=expand({'motion':'index'})['digit']))
    rejected(parse_motion,dict(job,hand=job['hand'][::-1]))
    conflict = deepcopy(job)
    conflict['hand'][2]['points'] = job['hand'][1]['points']
    rejected(plan,nex,tmp,conflict,0)
    print('PASS five chains at six times, blend symmetry, contact, invalid windows and ambiguous jobs')


def decoder():
    jobs = series(example('studies'))
    validate_batch(jobs)
    assert encode(jobs)==encode(series(example('stud-short')))
    for rows in ([{},{}],[{'acuity':.4}],['a','b'],[{'x':1},{}],[[0],[1]],
                 [{'seed':False},{}],[{},1],[{'pin.ear':1},{}]*3):
        rejected(series,dict(motion='stud',takes=rows))
    rejected(series,dict(motion='stud',takes=[{},dict(seed=1)],set=dict(seed=2)))
    rejected(series,dict(motion='stud',takes=[{},dict(seed=1)],vary=dict(seed=[1,2])))
    for key,bad in [('seed',75),('steps',17),('prompt','another adult'),('fps',8),
                    ('surface',dict(history=.2,relief=1.)),('frames',7)]:
        rejected(validate_batch,[jobs[0],dict(jobs[1],**{key:bad})])
    rejected(validate_batch,[jobs[0],jobs[0]])
    rejected(validate_batch,[jobs[0]])
    rejected(validate_batch,jobs+[jobs[0]])
    rejected(validate_batch,[expand({'motion':'fan'}),jobs[1]])
    for invalid in (None,{},dict(ear=.7,rim=float('nan')),dict(ear=True,rim=.2)):
        rejected(parse_motion,dict(jobs[0],pin=invalid))
    # A take must start with no previous decoder anchor. Field size
    # matches the 448x512 trial's half-resolution feature grid.
    rng = np.random.default_rng(41)
    anchor,raw = (rng.normal(size=(256,224,2)).astype('f') for _ in range(2))
    flow = np.zeros((128,112,5),dtype='f')
    link = np.zeros((128,112,2),dtype='f')
    def make():
        guide = PinnedGuide(.54,False)
        guide.maps = [(flow,link,.1)]
        return guide
    def one(g,j):
        g.configure(j,[0,1])
        assert g.anchor is None and g.last is None and g.index==0
        assert g.mix(anchor) is anchor
        return g.mix(raw)
    shared = make()
    for trial in jobs+jobs[::-1]:
        np.testing.assert_array_equal(one(shared,trial),one(make(),trial))
    np.testing.assert_array_equal(one(shared,jobs[0]),raw)
    assert not np.array_equal(one(shared,jobs[1]),raw)
    x = rng.uniform(0,255,size=(60,100,3))
    for dx in (-15,-2,0,9):
        found = match(x,np.roll(x,dx,axis=1),(27,8,22,30,20))
        assert abs(found['dx']-dx)<.04 and found['mae']==0
    rejected(match,raw,raw,(12,12,10,10,10))
    # Negative and positive controls on exact-width bars, then a gap
    # to ensure a neighbour does not inflate the reported support.
    for width in (8,12,16,20):
        image = np.zeros((96,96,3))
        image[:,48-width//2:48+width//2] = [220,178,143]
        image[:,64:75] = [220,178,143]
        a,b = np.array([47.5,14]),np.array([47.5,80])
        for offset in (-.5,0,.5):
            measured = coverage(image,a+[offset,0],b+[offset,0])
            assert max(abs(measured-width))<1
    print('PASS shared diffusion validation, state isolation, repeated take order, known patch displacement')


def requests(tokens):
    if tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        count = lambda x:len(enc.encode_ordinary(encode(x)))
    for name in ('fan','fan-edge','fan-right','fan-fit','wrist-right','studies','turn12'):
        req = example(name)
        jobs = series(req)
        for j in jobs:
            parse_motion(j)
        singles = [pack(req['motion'],j) for j in jobs]
        packed = pack_series(req['motion'],jobs) if len(jobs)>1 else singles[0]
        assert encode(series(packed))==encode(jobs)
        if tokens:
            full,individual,group = sum(map(count,jobs)),sum(map(count,singles)),count(packed)
            assert group<=individual<full
            print(encode(dict(name=name,encoding=enc.name,full=full,separate=individual,brief=group,
                              original=count(req))))
    print('PASS byte-exact assistant jobs')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',action='store_true')
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        hand(opts.nex.resolve(),tmp)
    decoder()
    requests(opts.tokens)
