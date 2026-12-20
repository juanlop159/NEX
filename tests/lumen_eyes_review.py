"""Inspect source and delivery separately, without re-rendering a turn."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from lumen_aim import control,digest,full,m,obs,point
from lumen_pupils import check,HERE
from ocular import Geometry


def collect(nex,name,job,src,before,cache,decoded,sibling=False,shots=None,lens=False):
    base,specs,rows,_=control(nex,src)
    turn=job/'turn'
    parent=m.manifest(before/'result.json')
    child=m.manifest(turn/'result.json')
    proof=child['identity']['continuity']
    assert proof['version']=='nex-eyes/1'
    if sibling or lens:
        baseline=parent['identity']['continuity']
        assert not (sibling and lens) and not baseline.get('cornea')
        assert not baseline.get('skin') and not baseline['lids_only'] and not proof['lids_only']
        for key in ('version','parent','control','input','frames'):
            assert proof[key]==baseline[key]
        assert len(parent['frames'])==len(child['frames'])==280
        if sibling:
            assert proof['skin'] and not proof.get('cornea')
            assert all(a['eyes']==b['eyes'] for a,b in zip(parent['frames'],child['frames']))
        else:
            assert proof['cornea'] and not proof['skin'] and child['lens']
            for k,(a,b) in enumerate(zip(parent['frames'],child['frames'])):
                assert a['tick']==b['tick']==k and a['role']==b['role']==rows[k,0]
                for key in ('original','input'):
                    assert a['eyes'][key]==b['eyes'][key]
                if rows[k,11]>.04:
                    assert a['sha256']==b['sha256']
    else:
        assert proof['parent']==digest(before/'result.json')
    assert proof['control']==digest(src/'result.json')
    assert child['identity']==dict(parent['identity'],continuity=proof)
    lumen=parent['identity']['lumen']
    index=parent['identity']['take']['job']['pair'].index(lumen['actor'])
    portable=not (sibling or lens) and proof['input']=='decoded-h264'
    old=before.parent/'kit' if portable else before
    videos=[digest(folder/'film.mp4') for folder in (old,turn)]
    assert videos==[f['exports']['film.mp4'] for f in (parent,child)]
    if decoded is None:
        decoded=before/'decoded.jsonl'
    paths={'png':[decoded if portable else before/'obs.jsonl',turn/'obs.jsonl'],
           'mp4':[decoded,turn/'decoded.jsonl']}
    if shots:
        assert (sibling or lens) and decoded==before/'decoded.jsonl'
        receipt=m.manifest(shots/'receipt.json')
        assert receipt['version']=='nex-shots/1'
        videos=[]
        paths['mp4']=[]
        for label,folder in [('before',before),('after',turn)]:
            output=receipt['outputs'][label]
            assert output['source']==digest(folder/'result.json')
            videos.append(digest(shots/(label+'.mp4')))
            assert videos[-1]==output['sha256']
            paths['mp4'].append(shots/(label+'.jsonl'))
    points={k:[obs(p) for p in pair] for k,pair in paths.items()}
    assert all(sorted(seq)==list(range(280)) for pair in points.values() for seq in pair)
    chart=Geometry(nex,cache,base['identity'],specs,index,lumen['subject'])
    records={k:[] for k in paths}
    try:
        for tick,row in enumerate(rows):
            if row[0]!=index or row[11]>=.05:
                for out in records.values():
                    out.append([tick,0])
                continue
            uv=full(chart.sample(row)[...,:2])
            targets=[]
            for eye,(x,y,r,_,theta) in enumerate(chart.rig['eyes']):
                c,s=np.cos(theta),np.sin(theta)
                targets.append([x,y]+1.14*r*(np.array([[c,-s],[s,c]])@row[44+3*eye:46+3*eye]))
            for medium,pair in points.items():
                marks=['leftPupil','rightPupil']
                assert all(seq[tick] and seq[tick].get(k) for seq in pair for k in marks)
                delta=np.array([[point(uv,seq[tick][k]) for k in marks] for seq in pair])-targets
                assert np.isfinite(delta).all()
                records[medium].append([tick,1+int(abs(row[1])>=15),*np.rint(1000*delta).astype(int).ravel().tolist()])
    finally:
        chart.close()
    for medium,data in records.items():
        doc=dict(take=name,actor=lumen['actor'],medium=medium,video=videos,
                 observed=[digest(p) for p in paths[medium]],rows=data)
        yield dict(doc,summary=check(nex,doc))


def compare(doc):
    # NEX reports a rounded mean. Comparing those printed numbers alone
    # would miss small increases, including Vera's front right pupil.
    groups={}
    for i,(key,line) in enumerate(zip(('FL','FR','TL','TR'),doc['summary'])):
        part=[r for r in doc['rows'] if r[1]==1+i//2]
        assert len(part)==line[0] and part
        j=2+(i%2)*2
        errors=[[math.hypot(r[k],r[k+1]) for r in part] for k in (j,j+4)]
        old,new=[math.fsum(a)/len(part) for a in errors]
        assert [math.floor(x+.5) for x in (old,new)]==line[1:3]
        groups[key]=dict(count=len(part),before=old/1000,after=new/1000,
                         delta=(new-old)/1000,worst_tick=line[6])
    return groups


def review(nex,docs):
    items={}
    for doc in docs:
        name,medium=doc['take'],doc['medium']
        assert re.fullmatch('[a-z0-9_-]{1,48}',name) and medium in ('png','mp4')
        pair=items.setdefault(name,{})
        assert medium not in pair
        for key in ('video','observed'):
            assert len(doc[key])==2 and all(re.fullmatch('[0-9a-f]{64}',s) for s in doc[key])
        assert len(doc['rows'])==280 and all(r[0]==k for k,r in enumerate(doc['rows']))
        assert check(nex,doc)==doc['summary']
        pair[medium]=doc
    assert items
    detail={}
    for name,pair in sorted(items.items()):
        assert set(pair)=={'png','mp4'},name
        a,b=pair['png'],pair['mp4']
        assert a['actor']==b['actor'] and a['video']==b['video']
        assert a['observed'][1]!=b['observed'][1]
        assert [p[:2] for p in a['rows']]==[p[:2] for p in b['rows']]
        detail[name]={k:compare(pair[k]) for k in ('png','mp4')}
    return detail


def alerts(detail):
    # Choose alerts before formatting. Never silently drop a positive delta.
    out={}
    for name,pair in detail.items():
        for medium,groups in pair.items():
            lost={k:float(format(v['delta'],'.4g')) for k,v in groups.items() if v['delta']>0}
            if lost:
                out[name+'.'+medium]=lost
    return dict(checked=8*len(detail),worse=out)


def baseline(doc):
    # Every recorded lens observation must start at the exact point
    # where its corresponding ordinary eye pass ended, including masks.
    path=HERE/'measurements/eyes'/(doc['take']+'-'+doc['medium']+'.json')
    old=json.loads(path.read_bytes())
    assert all(doc[k]==old[k] for k in ('take','actor','medium'))
    assert all(doc[k][0]==old[k][1] for k in ('video','observed'))
    assert all(row[:6]==prior[:2]+prior[6:] for row,prior in zip(doc['rows'],old['rows'],strict=True))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--details',action='store_true')
    p.add_argument('--gate',action='store_true',help='exit 3 if any mean increases')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--records',type=Path)
    group.add_argument('--cornea',action='store_true',help='replay the paired cornea measurements')
    group.add_argument('--emitter',action='store_true',help='replay the finite light measurements')
    group.add_argument('--wet',action='store_true',help='replay the wet surface measurements')
    group.add_argument('--sight',action='store_true',help='replay the corrected camera and lighting measurements')
    p.add_argument('--measure',nargs=5,metavar=('NAME','JOB','CONTROL','NIGHT','CACHE'))
    p.add_argument('--decoded',type=Path,help='original decoded MP4 observations')
    pair=p.add_mutually_exclusive_group()
    pair.add_argument('--sibling',action='store_true',help='compare paired eye revisions with and without --skin')
    pair.add_argument('--lens',action='store_true',help='compare paired eye revisions with and without --cornea')
    p.add_argument('--shots',type=Path,help='use paired films and their own two Vision logs with --sibling')
    args=p.parse_args()
    exe=args.nex.resolve()
    if args.measure:
        if not args.records or args.records.exists():
            p.error('specify a new --records directory')
        name,*paths=args.measure
        if args.shots and (not (args.sibling or args.lens) or args.decoded):
            p.error('--shots requires --sibling or --lens without --decoded')
        docs=list(collect(exe,name,*map(Path,paths),args.decoded,args.sibling,args.shots,args.lens))
    else:
        if args.decoded or args.sibling or args.shots or args.lens:
            p.error('--decoded, --sibling, --lens and --shots require --measure')
        tag='sight' if args.sight else 'wet' if args.wet else 'emitter' if args.emitter else 'cornea' if args.cornea else 'eyes'
        folder=args.records or HERE/'measurements'/tag
        docs=[json.loads(f.read_bytes()) for f in sorted(folder.glob('*.json'))]
        if not args.records:
            assert {d['take'] for d in docs}=={'nai','ubuntu','vera','ines','ciro','luz'}
            assert all([s[0] for s in d['summary']]==[68,68,64,64] for d in docs)
    detail=review(exe,docs)
    if args.cornea or args.emitter or args.wet or args.sight:
        for doc in docs:
            baseline(doc)
    if args.measure:
        args.records.mkdir()
        for doc in docs:
            path=args.records/(doc['take']+'-'+doc['medium']+'.json')
            path.write_text(json.dumps(doc,separators=(',',':'))+'\n')
    result=alerts(detail)
    print(json.dumps(detail if args.details else result,separators=(',',':'),allow_nan=False))
    if args.gate and result['worse']:
        raise SystemExit(3)
