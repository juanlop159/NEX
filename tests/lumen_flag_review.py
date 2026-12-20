"""Replay real Apple Vision measurements with both NEX engines, offline."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from lumen_eyes import HERE,control,digest
from lumen_flag_return import metrics


SOURCE='1cd912da3a4f7fa20ead7071c5c298d1e90a5869429f76fd0963c6d5c4912f7d'


PIER='38af87d942d27491f2db1ed2686af7fc436fd96b81ea5897b6682df6bda428a0'


def replay(exe,pier=False):
    pair=('vera' if pier else 'iria','eli')
    folder=HERE/'measurements'/('pier' if pier else 'profile')
    source=folder/'source.json'
    path=folder/'marks.f64.z'
    assert digest(source)==(PIER if pier else SOURCE)
    proof=json.loads(source.read_bytes())
    ctrl=HERE/pair[0]/'set/scene/control'
    assert digest(ctrl/'result.json')==proof['control']
    assert digest(HERE.parent/'orbit/observe.swift')==proof['observer']
    assert digest(path)==proof['sha256']
    data=np.frombuffer(zlib.decompress(path.read_bytes()),'<f8').reshape(2,2,280,72)
    assert np.isfinite(data).all()
    _,_,rows,_=control(exe,ctrl)
    result=dict(movies=proof['movies'])
    for medium,(a,b) in zip(('png','mp4'),data):
        result[medium]=dict(observed=proof[medium],people=metrics(exe,rows,a,b,pair))
    return result


def summary(doc):
    losses=[]
    for medium in ('png','mp4'):
        for actor,groups in doc[medium]['people'].items():
            for zone,scores in groups.items():
                error=scores['after'][-1]-scores['before'][-1]
                if error>0:
                    losses.append([medium,actor,zone,round(error,6),scores['worst']])
    return dict(groups=8,worse=losses)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('nex',type=Path)
    parser.add_argument('--details',action='store_true')
    parser.add_argument('--gate',action='store_true')
    parser.add_argument('--muelle',action='store_true')
    args=parser.parse_args()
    result=replay(args.nex.resolve(),args.muelle)
    brief=summary(result)
    print(json.dumps(result if args.details else brief,allow_nan=False,separators=(',',':')))
    if args.gate and brief['worse']:
        raise SystemExit(3)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
