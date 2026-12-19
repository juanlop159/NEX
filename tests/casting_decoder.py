"""Transfer two verified states between executors. Keep the state folder private."""
import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/casting'))
from take import sources
from shoot import timeline, render
from stages import prepare
from depth_keys import publish, seal, load_key, rss
from portrait_cast import manifest
from render import digest
from worker import require


def run(args):
    start = time.monotonic()
    require(__debug__ and not args.out.exists() and not args.out.is_symlink(), 'fresh folder')
    args.out.mkdir(parents=True)
    folder = args.input
    d = manifest(folder/'take.json')
    require(d['sources']==sources() and digest(folder/'production.json')==d['production'], 'wrong sources')
    plan = d['plan']
    a = SimpleNamespace(**plan, text=plan['subject'], log=[], keep=not plan['wardrobe'],
                        out=args.out, nex=args.nex, weights=args.weights, assets=args.assets,
                        replay=True, mp4=False)
    if args.assets:
        require(d['nex']==digest(a.nex), 'export on original host')
        prod, target = prepare(a)
        require(prod==manifest(folder/'production.json') and d['parent']==target[4], 'wrong production')
        states = []
        for name, field in zip(('actor','lids'), target):
            file = a.out/(name+'.f32')
            seal(file, field.astype('<f4').tobytes())
            states.append(dict(file=file.name,sha256=digest(file)))
        publish(a.out/'states.json',dict(take=digest(folder/'take.json'),states=states))
        print('Private states. Verify states.json SHA-256 on target:',digest(a.out/'states.json'))
        return
    require(args.states and args.sha and args.weights and args.backend, 'states, sha, weights and backend')
    require(digest(args.states/'states.json')==args.sha, 'wrong state manifest')
    doc = manifest(args.states/'states.json')
    require(doc['take']==digest(folder/'take.json') and [s['file'] for s in doc['states']]==
            ['actor.f32','lids.f32'], 'wrong transfer')
    actor, lids = [load_key(args.states,item)[0] for item in doc['states']]
    a.backend = args.backend
    prod = manifest(folder/'production.json')
    target = actor, lids, prod['fit']['rig'], [0,0], d['parent'], plan['backend']
    result = render(a, prod, target, timeline(a))
    require(len(d['frames'])==len(result['frames']), 'missing frames')
    for f,g in zip(d['frames'],result['frames']):
        require(f['tick']==g['tick'] and np.allclose(f['signal'],g['signal'],rtol=0,atol=1e-12)
                and np.allclose(f['controls'],g['controls'],rtol=0,atol=1e-12), 'control drift')
    if 'audio' in d:
        require(d['audio']['stems']==result['audio']['stems'], 'sound drift')
    publish(a.out/'decoder.json',dict(result, source=doc['take'], states=args.sha, nex=digest(a.nex),
                                     seconds=time.monotonic()-start, rss_bytes=rss(), backend=a.backend))
    print('PASS synchronized decoder',len(result['frames']),time.monotonic()-start,rss())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','input','out','assets','states','weights'):
        p.add_argument('--'+key, type=Path, required=key in ('nex','input','out'))
    p.add_argument('--backend',choices=['cpu','cuda','metal'])
    p.add_argument('--sha')
    run(p.parse_args())
