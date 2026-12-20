"""Score one further synthetic actor, using the original five controls plus their own."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lumen_eyes_review import alerts,review
from lumen_pupil_motion import inspect,obs
from lumen_shape import CAST,matches,measure,packed


def check(exe,job,sight=False):
    paths=[job/tag/'turn' for tag in ('eyes','sight' if sight else 'wet')]
    docs,proofs=zip(*(inspect(folder) for folder in paths))
    a,b=(d['identity']['continuity'] for d in docs)
    assert a['input']=='decoded-h264' and not any(a.get(k) for k in ('wet','cornea','skin','lids_only'))
    assert b['wet'] and b['cornea'] and docs[1]['lens']['film']=='nex-tear/2'
    assert b.get('fixation')==(dict(start=-1,stop=-1,reflection=100) if sight else None)
    assert docs[1]['identity']==dict(docs[0]['identity'],continuity=b)
    assert docs[1]['audio']==docs[0]['audio']
    assert all(a[k]==b[k] for k in ('input','parent','frames','control','nex'))
    assert a['nex']==hashlib.sha256(exe.read_bytes()).hexdigest()
    name=docs[0]['identity']['lumen']['actor']
    assert name not in CAST and name==docs[0]['identity']['take']['job']['pair'][0]
    pairs=[json.loads(f.read_bytes()) for f in sorted((job/'pares').glob('*.json'))]
    result={'actor':name,'proofs':proofs,'gaze':alerts(review(exe,pairs)),'shape':{}}
    assert result['gaze']['checked']==8
    for pair in pairs:
        medium=pair['medium']
        assert name==pair['actor']==pair['take']
        assert pair['video']==[p['film'] for p in proofs]
        assert pair['observed']==[p[medium] for p in proofs]
        controls,ticks,_=packed(medium)
        assert ticks.tolist()==[r[0] for r in pair['rows'] if r[1]]
        for (tick,group,*_),f,g in zip(pair['rows'],docs[0]['frames'],docs[1]['frames'],strict=True):
            assert f['tick']==g['tick']==tick and f['yaw']==g['yaw']
            assert f['role']==g['role']==int(82<=tick<146 or tick>=211)
            if group:
                assert not f['role'] and group==1+int(abs(f['yaw'])>=15)
            else:
                assert f['sha256']==g['sha256']
        rows=[]
        for path in paths:
            faces=obs(path/('obs.jsonl' if medium=='png' else 'decoded.jsonl'))
            assert sorted(faces)==list(range(280))
            for k in ticks:
                face=faces[k]
                points=np.vstack([face[part] for part in ('leftEye','rightEye','nose','outerLips')])
                assert points.shape==(34,2) and ((points>=0)&(points<=1)).all()
                rows.append([docs[0]['frames'][k]['yaw'],*(points*[704,396]).ravel()])
        rows=np.array(rows,dtype='<f4').reshape(2,132,69)
        # Freeze the gallery before observing either return shot.
        assert np.array_equal(controls[0,0,:,0],rows[0,:,0])
        gallery=np.concatenate([controls[:5,0,:72],rows[:1,:72]])
        query=rows[:,72:].reshape(120,69)
        scores=measure(exe,gallery,query).reshape(2,60,6,5)
        flags=np.stack([matches(s[:,:,-1],5) for s in scores])
        result['shape'][medium]=dict(hits=flags.sum(1).tolist(),
            miss=[ticks[72:][~v].tolist() for v in flags],
            new_miss=ticks[72:][flags[0]&~flags[1]].tolist(),
            mean=scores[:,:,5,-1].astype(float).mean(1).tolist())
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('job',type=Path)
    p.add_argument('--gate',action='store_true')
    p.add_argument('--sight',action='store_true',help='use scene directions in sight/turn')
    args=p.parse_args()
    report=check(args.nex.resolve(),args.job,args.sight)
    print(json.dumps(report,allow_nan=False,separators=(',',':')))
    if args.gate and (report['gaze']['worse'] or any(r['new_miss'] for r in report['shape'].values())):
        raise SystemExit(3)
