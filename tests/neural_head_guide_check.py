"""Head controls, occlusion isolation, short requests and their exact equivalents."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'tools'),str(ROOT/'tools/neural')]
from brief import encode, series
from head_turn import transfer, displacement, resample, SingleGuide, limit_stretch
from motion import parse_motion


def run(tokens):
    rng = np.random.default_rng(97)
    for offsets in rng.uniform(-80,80,size=(100,112)):
        offsets[::11] = 0
        result = limit_stretch(offsets)
        assert (np.diff(result)+4>=2.6-1e-10).all()
        assert np.max(np.abs(result[::11]))<1e-10
        assert np.all(abs(result)<=abs(offsets)+1e-10)
    for stride in (2,8):
        n = 64//stride
        a = np.full((n,n,4),2.,dtype='f')
        b = np.full_like(a,11.)
        grid = np.zeros((16,16,7),dtype='f')
        # Values in the hidden input must not leak through interpolation.
        grid[:,:8,4] = 1
        grid[:,8:,5] = 1
        field,coverage = transfer([a,b],grid,.25,stride)
        assert field.dtype==np.float32 and np.all(field[:,0]==2) and np.all(field[:,-1]==11)
        assert np.all(coverage[:,0]==.75) and np.all(coverage[:,-1]==.25)
        grid[:,:,4:6] = 0
        field,coverage = transfer([a,b],grid,.5,stride)
        assert np.isfinite(field).all() and not field.any() and not coverage.any()
    single, = series({'motion':'pivot'})
    parse_motion(single)
    left, = series(json.loads((ROOT/'examples/brief/left-turn.json').read_bytes()))
    assert {k:v for k,v in single.items() if k!='head'}==left
    small, = series(json.loads((ROOT/'examples/brief/pivot-cpu.json').read_bytes()))
    parse_motion(small)
    synthetic = np.zeros((64,64,7),dtype='f')
    synthetic[20:50,15:45,6] = 4
    synthetic[20:50,15:45,4] = 1
    synthetic[:,:,0] = np.arange(64)*4+2
    identity = displacement(synthetic,synthetic,small['head'])
    grid = np.arange(32*32*4,dtype='f').reshape(32,32,4)
    assert np.array_equal(grid,resample(grid,identity,8)[0])
    synthetic[:,:,4] = 0
    hidden = displacement(synthetic,synthetic,small['head'])
    guide = SingleGuide(.8,False)
    guide.maps.append(hidden)
    sample = np.ones((128,128,2),dtype='f')
    guide.mix(sample)
    assert not guide.mix(sample*0).any()
    try:
        parse_motion(series({'motion':'pivot','set':{'head.start.0':222}})[0])
    except ValueError:
        pass
    else:
        raise AssertionError('allowed a moving pivot in a fixed camera shot')
    for name in ('profile','views','pivot','pivot-cpu'):
        request = json.loads((ROOT/f'examples/brief/{name}.json').read_bytes())
        job, = series(request)
        parse_motion(job)
        row = dict(example=name)
        edits = {f'head.{k}.{i}':x for k in ('start','finish')
                 for i,x in enumerate(job['head'][k])}
        explicit = dict(motion=request['motion'],set={**request.get('set',{}),**edits})
        assert encode(series(explicit)[0])==encode(job)
        if tokens:
            import tiktoken
            encoder = tiktoken.get_encoding('o200k_base')
            count = lambda v:len(encoder.encode_ordinary(encode(v)))
            row.update(encoding=encoder.name,job=count(job),brief=count(request))
            if name=='views':
                row['explicit']=count(explicit)
                assert row['brief']<row['explicit']<row['job']
        print(encode(row))
    assert len(series(dict(request,vary={'seed':[2,4]})))==2
    for invalid in [dict(request,motion='turn'),dict(request,views=[]),
                    dict(request,views=[[10,11,50,True],[10,11,50,60]]),
                    dict(request,views=[[10,11,50,41],[10,11,50,91]]),
                    dict(request,vary={'head.finish.3':[-55,-65]}),
                    *[dict(request,set={k:v}) for k,v in [('head.start.0',99),('share',.4),
                       ('frames',2),('head.restart',2),('head.features',1.1)]]]:
        try:
            for j in series(invalid):
                parse_motion(j)
        except ValueError:
            continue
        raise AssertionError(invalid)
    for edit in [dict(memory='moments'),dict(joint={}),dict(head=dict(job['head'],foo=3))]:
        try:
            parse_motion(dict(job,**edit))
        except ValueError:
            continue
        raise AssertionError(edit)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('--tokens',action='store_true')
    run(p.parse_args().tokens)
