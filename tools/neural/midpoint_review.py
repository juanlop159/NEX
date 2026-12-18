"""Hide alternate frames of NEX shots and reconstruct them from neighbours only."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from inbetween import mid, read
from render import digest
from review import detail_energy
from worker import require


def evaluate(nex,source):
    doc,frames = read(source)
    require(len(frames)>=3,'three original frames required')
    values = []
    with tempfile.TemporaryDirectory(prefix='nex-holdout-') as td:
        for k in range(1,len(frames)-1,2):
            left,right = frames[k-1],frames[k+1]
            estimate,_,planes = mid(nex,Path(td),left,right)
            moving = np.abs(left.astype('f')-right).mean(-1)>=8
            target = frames[k]
            detail = detail_energy(target)
            def score(z):
                diff = np.abs(np.rint(z).astype('d')-target)
                return dict(mae=float(diff.mean()),mse=float(np.mean(diff**2)),
                            moving_mae=float(diff[moving].mean()) if moving.any() else None,
                            detail_gap=abs(detail_energy(np.rint(z))-detail))
            values.append(dict(target=k,sha256=doc['frames'][k]['sha256'],
                          active=int(moving.sum()),metrics=dict(copy=score(left),
                          average=score(planes[...,0]),coarse=score(planes[...,1]),
                          fine=score(planes[...,2]),learned=score(estimate))))
    return dict(source=digest(source/'receipt.json'),held_out=values)


def summarize(rows):
    # One vote per missing frame. A stationary pair has no moving-pixel metric.
    return {name:{key:float(np.mean(data)) if data else None
                  for key in ('mae','mse','moving_mae','detail_gap')
                  for data in [[r['metrics'][name][key] for r in rows if r['metrics'][name][key] is not None]]}
            for name in ('copy','average','coarse','fine','learned')}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('source',nargs='+',type=Path)
    args = p.parse_args()
    if not __debug__ or args.out.exists():
        p.error('enable assertions and use a new file')
    start = time.monotonic()
    studies = []
    rows = []
    for folder in args.source:
        result = evaluate(args.nex,folder)
        studies.append(result)
        values = result['held_out']
        rows.extend(values)
        print(folder.name,len(values),{k:round(v['mae'],4) for k,v in summarize(values).items()},flush=True)
    summary = summarize(rows)
    print(len(rows),summary)
    report = dict(version='nex-midpoint-review/1',nex_sha256=digest(args.nex),studies=studies,
                  summary=summary,elapsed_s=time.monotonic()-start)
    with args.out.open('x') as f:
        f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
