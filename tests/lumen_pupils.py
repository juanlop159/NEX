"""Independent per-eye audit for two matched MP4 observations. No image generation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_aim import Chart,control,digest,full,m,obs,point
from lumen_study import HERE
from continuity import vector


def track(nex,src,before,after,cache):
    original,specs,rows,_=control(nex,src)
    films=[m.manifest(d/'result.json') for d in (before,after)]
    start,end=[film['identity'] for film in films]
    assert end['continuity']['control']==digest(src/'result.json')
    assert start['lumen']==end['lumen'] and start['take']==end['take']
    assert start['rows']==end['rows']==original['identity']['rows']
    assert start['inputs']==end['inputs'] and films[0]['audio']['stems']==films[1]['audio']['stems']
    points=[]
    for doc,path in zip(films,(before,after)):
        assert digest(path/'film.mp4')==doc['exports']['film.mp4']
        points.append(obs(path/'decoded.jsonl'))
        assert sorted(points[-1])==list(range(280))
    actor=end['lumen']['actor']
    index=end['take']['job']['pair'].index(actor)
    chart=Chart(nex,cache,original['identity'],specs,index)
    out=[]
    try:
        assert digest(chart.path)==end['lumen']['subject']
        for k,row in enumerate(rows):
            if row[0]!=index or row[11]>=.05:
                out.append([k,0])
                continue
            field=full(chart.sample(row)[...,:2])
            values=[k,1+int(abs(row[1])>=15.)]
            for seen in points:
                for eye,name in enumerate(('leftPupil','rightPupil')):
                    assert seen[k] and seen[k].get(name),(k,name)
                    x,y,r,h,angle=chart.rig['eyes'][eye]
                    dx,dy=row[44+3*eye:46+3*eye]
                    c,s=np.cos(angle),np.sin(angle)
                    target=np.array([x,y])+1.14*r*np.array([c*dx-s*dy,s*dx+c*dy])
                    error=point(field,seen[k][name])-target
                    assert np.isfinite(error).all()
                    values.extend(np.rint(1000*error).astype(int).tolist())
            out.append(values)
    finally:
        chart.close()
    return dict(actor=actor,video=[f['exports']['film.mp4'] for f in films],
                observed=[digest(d/'decoded.jsonl') for d in (before,after)],rows=out)


def reference(data):
    answer=[]
    for zone in (1,2):
        part=[p for p in data if p[1]==zone]
        for eye in (0,1):
            if not part:
                answer.append([0]*7)
                continue
            values=np.array(part,dtype=np.float64)
            a,b=np.split(values[:,2:].reshape(-1,4,2)[:,eye::2],2,axis=1)
            a,b=a[:,0],b[:,0]
            first,last=[np.linalg.norm(x,axis=1) for x in (a,b)]
            delta=last-first
            numbers=[first.mean(),last.mean(),*b.mean(0),delta.max()]
            answer.append([len(part),*np.floor(np.array(numbers)+.5).astype(int).tolist(),
                           part[int(delta.argmax())][0]])
    return answer


def run(nex,data,mode):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'pupils.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
        raw=subprocess.check_output([nex.resolve(),mode,HERE/'pupils.nex'],cwd=tmp,timeout=30,
                                    env=dict(os.environ,NEX_NO_UPDATE='1'),stderr=subprocess.PIPE)
    answer=np.stack([vector(line,7) for line in raw.splitlines()])
    assert answer.shape==(4,7) and np.array_equal(np.rint(answer),answer)
    return answer.astype(int).tolist()


def check(nex,doc):
    x=doc['rows']
    expected=reference(x)
    assert sum(r[0] for r in expected)>0
    for mode in ('interpret','run'):
        assert run(nex,x,mode)==expected
    return expected


def challenge(nex):
    x=[[i,0] for i in range(280)]
    x[13]=[13,1,3000,4000,0,0,0,0,0,5000]
    x[19]=[19,2,0,0,0,-4000,0,0,0,-4000]
    result=check(nex,dict(rows=x))
    assert result[0]==[1,5000,0,0,0,-5000,13] and result[1]==[1,0,5000,0,5000,5000,13]
    for wrong in ([12,0],[13,1],[13,2,0,0,0,0,0,0,0,512001]):
        bad=x.copy()
        bad[13]=wrong
        try:
            run(nex,bad,'run')
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('invalid observation accepted')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--measure',type=Path,nargs=4,metavar=('CONTROL','PREVIOUS','NIGHT','CACHE'))
    p.add_argument('--replay',type=Path,nargs='+')
    a=p.parse_args()
    exe=a.nex.resolve()
    challenge(exe)
    if a.measure:
        doc=track(exe,*a.measure)
        print(json.dumps(dict(doc,summary=check(exe,doc)),separators=(',',':')))
    elif a.replay:
        for f in a.replay:
            doc=json.loads(f.read_bytes())
            for key in ('video','observed'):
                assert len(doc[key])==2 and all(len(h)==64 and len(bytes.fromhex(h))==32 for h in doc[key])
            assert check(exe,doc)==doc['summary']
            print(doc['actor'],doc['summary'])
    else:
        print('PASS opposing errors, missing observations, order and bounds')
