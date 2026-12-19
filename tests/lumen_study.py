"""Recompile controls and remeasure MP4s and pupil motion with frozen observations."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np
from lumen_measure import ROOT,SHOT,TURNS,bank,digest,evaluate,m,obs
from beacon_measure import summary
from prism_study import video
HERE=ROOT/'tools/lumen'
sys.path.insert(0,str(HERE))
from chart import control
from finish import sources,takes

STUDY=HERE/'study'


def gaze(nex,eyes,rows):
    records=[]
    for k in SHOT:
        face=eyes[k]
        ok=bool(face and face.get('leftPupil') and face.get('rightPupil'))
        status=int(rows[k,11]<.05) if ok else 2
        xy=[]
        for side in ('left','right'):
            diff=(np.mean(face[side+'Pupil'],axis=0)-np.mean(face[side+'Eye'],axis=0)) if ok else np.zeros(2)
            xy.extend(np.rint(diff*[704000,396000]).astype(int).tolist())
        records.append([k,status,*xy])
    q=np.asarray(records,dtype=np.int64)
    centers=np.flatnonzero(np.convolve((q[:,1]==1).astype(int),np.ones(3),'valid')==3)
    jumps=np.sum(np.diff(q[:,2:],n=2,axis=0)[centers]**2,axis=1)
    expected=[len(jumps),int(np.sum(q[:,1]==2)),int(q[centers[jumps.argmax()]+1,0]),
              int(np.sqrt(jumps.mean()/2)+.5)]
    with tempfile.TemporaryDirectory() as root:
        (Path(root)/'gaze.json').write_text(json.dumps(records))
        for mode in ('run','interpret'):
            data=subprocess.check_output([nex,mode,HERE/'gaze.nex'],cwd=root,timeout=45)
            assert json.loads(data)==expected,(data,expected)
    return expected


def check(nex,name,seen):
    actor='ines' if name=='natural' else name
    p,c=STUDY/name,STUDY/actor
    read=lambda path:m.manifest(path)
    doc,paused,picks,report=[read(p/(k+'.json')) for k in ('result','paused','picks','measure')]
    base=read(c/'control.json')
    match=read(c/'matched.json')
    assert match==dict(base,exports=match['exports'])
    ident=doc['identity']
    pair=ident['take']['job']['pair']
    proof=ident['lumen']
    assert actor==proof['actor']==pair[0] and proof['programs']==sources()
    assert proof['source']==digest(c/'control.json') and proof['base']==base['identity']['nex']
    assert ident==dict(base['identity'],nex=ident['nex'],lumen=proof)
    assert (proof['tint'] is not None)==(name=='ines')
    if actor=='ciro':
        assert digest(STUDY/'ciro.png')==proof['subject']
    assert paused['identity']==ident and paused['frames']==doc['frames'][:43] and paused['runs']==doc['runs'][:1]
    assert [(r['first'],r['count'],r['unet']) for r in doc['runs']]==[(0,43,0),(43,237,0)]
    assert len(base['audio']['stems'])==4 and base['audio']['stems']==doc['audio']['stems']
    with tempfile.TemporaryDirectory() as folder:
        source=Path(folder)
        (source/'result.json').write_bytes((c/'control.json').read_bytes())
        _,_,rows,_=control(nex,source)
    ticks=takes.select(nex,rows,'giro')
    assert len(ticks)==4 and picks['identity']==dict(ident,ticks=ticks)
    assert picks['frames']==[doc['frames'][i] for i in ticks] and all(r['unet']==0 for r in picks['runs'])
    assert len(doc['frames'])==280
    changed=0
    for k,f in enumerate(doc['frames']):
        old=base['frames'][k]
        assert f['tick']==k and f['role']==old['role']
        if old['role']:
            assert f==old
        else:
            changed+=1
            assert f['sha256']!=old['sha256'] and 0<f['changed_px']<=704*396-f['protected_px']<704*396
            if rows[k,11]>=.86:
                assert not f['iris_px']
        if k in (158,170):
            assert digest(p/f'frame_{k:03d}.png')==f['sha256']
    assert doc['frames'][158]['iris_px']>0==doc['frames'][170]['iris_px']
    assert changed==report['changed']==147 and report['preserved']==133
    assert sorted(obs(p/'obs.jsonl'))==list(range(280))
    before=c/'before.mp4'
    if not before.is_file():
        before=HERE.parent/'prism/study'/actor/'before.mp4'
    info={}
    for key,path,points,data in [('control',before,c/'before.jsonl',match),
                                 ('lumen',p/'final.mp4',p/'decoded.jsonl',doc)]:
        assert digest(path)==data['exports']['film.mp4']
        eyes=obs(points)
        assert sorted(eyes)==list(range(280))
        if path not in seen:
            video(path)
            with tempfile.TemporaryDirectory() as folder:
                work=Path(folder)
                (work/'film.mp4').write_bytes(path.read_bytes())
                (work/'decoded.jsonl').write_bytes(points.read_bytes())
                (work/'result.json').write_text(json.dumps(data))
                seen[path]=evaluate(work,bank(actor,STUDY),pair,True)
        scores=seen[path]
        expected=report[key]['mp4']
        for k,r in scores['frames'].items():
            assert all(r[field]==expected['frames'][k][field] for field in ('chosen','target'))
        for kind in ('png','mp4'):
            x=report[key][kind]
            assert x['shot']==summary(x['frames'],SHOT) and x['turns']==summary(x['frames'],TURNS)
        info[key]=dict(png=report[key]['png']['shot']['hits'],mp4=scores['shot']['hits'],
                       turns=scores['turns']['hits'],gaze=gaze(nex,eyes,rows))
    def hit(key,t):
        row=report[key]['mp4']['frames'][str(t)]
        return row['chosen']==row['target']
    lost=[i for i in SHOT if hit('control',i) and not hit('lumen',i)]
    spans=[list(g) for _,g in itertools.groupby(enumerate(lost),lambda x:x[1]-x[0])]
    worst=max(spans,key=len,default=[])
    info['loss']=[worst[0][1],worst[-1][1]] if worst else []
    print(name,info,flush=True)
    return info


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--write',type=Path,help='write a new summary outside the study')
    a=parser.parse_args()
    if not a.write:
        assert {p.relative_to(STUDY).as_posix():digest(p) for p in STUDY.rglob('*')
                if p.is_file() and p!=STUDY/'manifest.json'}==m.manifest(STUDY/'manifest.json')
    seen={}
    data={k:check(a.nex.resolve(),k,seen) for k in ('ciro','luz','nai','natural','ines')}
    tokens=m.manifest(STUDY/'tokens.json')
    movie=m.manifest(STUDY/'ciro/result.json')
    replay=m.manifest(STUDY/'replay-result.json')
    pause=m.manifest(STUDY/'replay-paused.json')
    assert digest(STUDY/'replay-control.json')==replay['identity']['lumen']['source']
    assert replay['frames']==movie['frames'] and replay['exports']==movie['exports']
    assert tokens['paused']==digest(STUDY/'replay-paused.json') and pause['frames']==replay['frames'][:43]
    assert tokens['movie']==movie['exports']['film.mp4'] and tokens['stems']==movie['audio']['stems']
    assert tokens['nex']==movie['identity']['nex'] and tokens['encoding']=='o200k_base'
    for key,n in [('explicit',78),('short',35)]:
        stats=tokens['sessions'][key]
        assert sum(x['input']+x['output'] for x in stats['messages'])==n
        assert stats['photos']==m.manifest(STUDY/'ciro/picks.json')['identity']['ticks']
    if a.write:
        with a.write.open('x') as f:
            json.dump(data,f,indent=2)
    else:
        assert (STUDY/'results.js').read_text()=='window.lumen='+json.dumps(data,indent=2)+';\n'
    print('PASS 9 MP4s, 1400 frames in receipts, 20 photo matches, gaze and token receipts')


if __name__=='__main__':
    main()
