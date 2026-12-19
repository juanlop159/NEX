"""Verify native scene controls. Optionally identify drift in another binary without changing references."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/beacon'))
from engine import compile_take,digest,content,sources,HERE,m


def audit(nex,other=None):
    report=dict(checked=digest(nex),other=digest(other) if other else None,scenes={})
    for key in ('station','pier','quay'):
        record=m.manifest(HERE/'study'/key/'result.json')['identity']
        _,rows,cue=compile_take(nex,record['take'])
        assert record['sources']==sources()
        assert record['rows']==content(rows.tolist()),'row drift in '+key+' (build with --scene)'
        assert record['audio']==content(cue),'score drift in '+key
        summary=dict(rows=record['rows'],audio=record['audio'])
        if other:
            _,test,sound=compile_take(other,record['take'])
            diff=np.abs(test-rows)
            assert np.isfinite(diff).all()
            first=None
            if diff.any():
                i,j=map(int,np.argwhere(diff)[0])
                first=[i,j,float(rows[i,j]),float(test[i,j])]
            summary.update(different=int(np.count_nonzero(diff)),first=first,maximum=float(diff.max()),
                           columns=np.flatnonzero(diff.max(axis=0)).tolist(),
                           same_audio=content(sound)==content(cue))
        report['scenes'][key]=summary
    return report


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--compare',type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.nex.resolve(),args.compare.resolve() if args.compare else None),indent=2))
