"""Compare Vision pupils on the same shots to independent head-space gaze targets.

Use only paired, unoccluded frames. Distances are in the neutral 512px
material, not a world-space gaze angle or a biometric similarity score.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lumen_study import obs, control, m, digest
from chart import Chart, full


def point(field,marker):
    u,v=np.asarray(marker).mean(axis=0)*[704,396]-.5
    x,y=int(u),int(v)
    assert 0<=u<703 and 0<=v<395
    wx,wy=u-x,v-y
    return ((1-wy)*((1-wx)*field[y,x]+wx*field[y,x+1])+
            wy*((1-wx)*field[y+1,x]+wx*field[y+1,x+1]))


def compare(nex,src,first,last,cache):
    original,specs,rows,_=control(nex,src)
    result=m.manifest(last/'result.json')
    proof=result['identity']['continuity']
    parent=m.manifest(first/'result.json')
    assert digest(src/'result.json')==proof['control']
    assert digest(first/'result.json')==(proof['portrait'] or proof['source'])
    assert dict(parent['identity'],continuity=proof)==result['identity']
    actor=result['identity']['lumen']['actor']
    index=result['identity']['take']['job']['pair'].index(actor)
    chart=Chart(nex,cache,original['identity'],specs,index)
    keys=['leftPupil','rightPupil']
    points={(medium,side):obs(d/file) for side,d in [('before',first),('after',last)]
            for medium,file in [('png','obs.jsonl'),('mp4','decoded.jsonl')]}
    vectors={k:[] for k in points}
    selected,skipped=[],[]
    try:
        for k,row in enumerate(rows):
            if row[0]!=index or row[11]>=.05:
                continue
            if not all(p[k] and all(p[k].get(key) for key in keys) for p in points.values()):
                skipped.append(k)
                continue
            selected.append(k)
            uv=full(chart.sample(row)[...,:2])
            expected=[]
            for eye,(x,y,w,_,a) in enumerate(chart.rig['eyes']):
                rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                expected.append(np.array([x,y])+1.14*w*(rot@row[44+3*eye:46+3*eye]))
            for name,p in points.items():
                centers=np.stack([point(uv,p[k][key]) for key in keys])
                vectors[name].append(centers-expected)
    finally:
        chart.close()
    stats={}
    for (medium,side),values in vectors.items():
        d=np.linalg.norm(values,axis=2)
        assert d.shape==(len(selected),2) and np.isfinite(d).all()
        stats.setdefault(medium,{})[side]=dict(mean=d.mean(),median=float(np.median(d)),
                p95=float(np.percentile(d,95)),per_eye=d.mean(axis=0).tolist())
    return dict(actor=actor,paired=selected,missing=skipped,metrics=stats)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','control','first','last','cache'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.nex.resolve(),a.control,a.first,a.last,a.cache),indent=2,allow_nan=False))
