"""Replay real Apple Vision measurements with both NEX engines, offline."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from lumen_eyes import HERE,digest
from lumen_flag_review import summary
from lumen_flag_return import metrics


SOURCE='ec658dbd1b91426b6922009a9a2c49043b6bcf18015d584a01475b587d1d7059'


REVERSE='0e16d3098bfff5f627fa47b33dac68451127190a876ce58a7148a0703fbbbac6'


def replay(exe,reverse):
    pair=('mara','eli')
    folder=HERE/'measurements'/'mark'
    source=folder/'source.json'
    path=folder/'marks.f64.z'
    assert digest(source)==SOURCE
    proof=json.loads(source.read_bytes())
    assert digest(HERE.parent/'orbit/observe.swift')==proof['observer']
    assert digest(path)==proof['sha256']
    data=np.frombuffer(zlib.decompress(path.read_bytes()),'<f8').reshape(2,2,280,72)
    assert np.isfinite(data).all()
    rows=np.zeros((280,12))
    rows[:,[0,1,11]]=proof['rows']
    if reverse:
        source=folder/'reverse.json'
        path=folder/'reverse.f64.z'
        assert digest(source)==REVERSE
        other=json.loads(source.read_bytes())
        assert other['baseline']==SOURCE and other['control']==proof['control']
        assert other['observer']==proof['observer'] and other['movies'][0]==proof['movies'][0]
        assert digest(path)==other['sha256']
        new=np.frombuffer(zlib.decompress(path.read_bytes()),'<f8').reshape(2,280,72)
        assert np.isfinite(new).all()
        for medium in ('png','mp4'):
            assert other[medium][0]==proof[medium][0]
        data=np.stack([data[:,0],new],axis=1)
        proof=other
    result=dict(movies=proof['movies'])
    for medium,(a,b) in zip(('png','mp4'),data):
        result[medium]=dict(observed=proof[medium],people=metrics(exe,rows,a,b,pair))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('nex',type=Path)
    parser.add_argument('--details',action='store_true')
    parser.add_argument('--gate',action='store_true')
    parser.add_argument('--contraplano',action='store_true')
    args=parser.parse_args()
    result=replay(args.nex.resolve(),args.contraplano)
    brief=summary(result)
    print(json.dumps(result if args.details else brief,allow_nan=False,separators=(',',':')))
    if args.gate and brief['worse']:
        raise SystemExit(3)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
