"""Compare a directed return to one fixed gallery from the unedited first shot."""
import argparse
import json
from pathlib import Path

import numpy as np

from lumen_pupil_motion import inspect,obs
from lumen_shape import CAST,matches,measure,packed


def check(exe,scene,score):
    paths=[scene,score]
    docs,proofs=zip(*(inspect(p) for p in paths))
    a,b=[d['identity']['continuity'] for d in docs]
    assert a['fixation']==dict(start=-1,stop=-1,reflection=100)
    assert b['fixation']['score']==[[47,67,1,100],[146,166,1,65]]
    assert docs[1]['identity']==dict(docs[0]['identity'],continuity=b)
    assert all(a[k]==b[k] for k in ('input','parent','frames','control','nex'))
    assert docs[0]['audio']==docs[1]['audio']
    actor=docs[0]['identity']['lumen']['actor']
    assert actor not in CAST and actor==docs[0]['identity']['take']['job']['pair'][0]
    result=dict(actor=actor,proofs=proofs,controls=list(CAST[:5]),shape={})
    for medium,log in [('png','obs.jsonl'),('mp4','decoded.jsonl')]:
        controls,ticks,_=packed(medium)
        assert len(ticks)==132 and ticks[71]<82 and ticks[72]==146
        frames=docs[0]['frames']
        assert all(frames[k]['role']==0 for k in ticks)
        assert all(x['yaw']==y['yaw'] and x['role']==y['role'] and
                   x['eyes']['input']==y['eyes']['input']
                   for x,y in zip(frames,docs[1]['frames'],strict=True))
        data=[]
        for folder in paths:
            faces=obs(folder/log)
            assert sorted(faces)==list(range(280))
            rows=[]
            for k in ticks:
                points=np.vstack([faces[k][part] for part in ('leftEye','rightEye','nose','outerLips')])
                assert points.shape==(34,2) and ((points>=0)&(points<=1)).all()
                rows.append([frames[k]['yaw'],*(points*[704,396]).ravel()])
            data.append(rows)
        data=np.asarray(data,dtype='<f4')
        assert np.array_equal(controls[0,0,:,0],data[0,:,0])
        # Never learn the candidate's own face from its directed first gesture.
        gallery=np.concatenate([controls[:5,0,:72],data[:1,:72]])
        query=data[:,72:].reshape(120,69)
        scores=measure(exe,gallery,query).reshape(2,60,6,5)
        flags=np.stack([matches(s[:,:,-1],5) for s in scores])
        groups={}
        for tag,mask in [('all',ticks[72:]>=146),('gesture',ticks[72:]<167),
                         ('oblique',np.abs(data[0,72:,0])>=15)]:
            assert mask.any()
            groups[tag]=dict(count=int(mask.sum()),hits=flags[:,mask].sum(1).tolist(),
                 new_miss=ticks[72:][mask&flags[0]&~flags[1]].tolist(),
                 mean=scores[:,mask,5,-1].astype(float).mean(1).tolist())
        result['shape'][medium]=groups
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('nex','scene','score'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    report=check(args.nex.resolve(),args.scene,args.score)
    print(json.dumps(report,allow_nan=False,separators=(',',':')))
    if any(group['all']['new_miss'] for group in report['shape'].values()):
        raise SystemExit(3)
