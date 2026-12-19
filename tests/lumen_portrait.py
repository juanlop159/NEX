"""Verify the portable portrait receipts, re-decode all MP4s and exercise learned eyelids."""
import argparse
import itertools
import json
from pathlib import Path
import os
import tempfile

import numpy as np
from PIL import Image

from lumen_study import STUDY,HERE,SHOT,TURNS,bank,m,obs,summary,video,gaze,control,digest,evaluate
from softlight import blink,crease,programs

ARCHIVE=HERE/'portraits'


def lids():
    uniform=np.ones((512,512,3),dtype='f')
    ruled=uniform.copy()
    ruled[159:162]=.1
    eye=[160,160,23,9,0]
    assert crease(ruled,eye)==0 and crease(uniform,eye)>.35
    v,u=np.mgrid[120:210,110:370].astype('f')
    field=np.stack([u+.5,v+.5],axis=2)
    rig={'eyes':[eye,[280,160,23,9,0]]}
    row=np.zeros(55)
    pic=np.full((*v.shape,3),133,dtype='f')
    assert not blink(pic,field,rig,uniform,row).any() and np.all(pic==133)
    row[11]=1
    zone=blink(pic,field,rig,ruled,row)
    assert zone.any() and np.all(pic[~zone]==133)
    for cx in (160,280):
        profile=pic[:,cx-110,0]
        assert list(np.flatnonzero(profile<55))==[39,40,41]


def metrics(before,after):
    def summary_row(d,g):
        return dict(png=d['png']['shot']['hits'],mp4=d['mp4']['shot']['hits'],
                    turns=d['mp4']['turns']['hits'],gaze=g)
    def hit(d,k):
        f=d['mp4']['frames'][str(k)]
        return f['target']==f['chosen']
    lost=[k for k in SHOT if hit(before,k) and not hit(after,k)]
    runs=[list(g) for _,g in itertools.groupby(enumerate(lost),lambda x:x[1]-x[0])]
    worst=max(runs,key=len,default=[])
    return dict(control=summary_row(before,before['gaze']),lumen=summary_row(after,after['gaze']),
                loss=[worst[0][1],worst[-1][1]] if worst else [])


def movie(nex,actor,previous):
    p=ARCHIVE/actor
    src=STUDY/actor
    base=m.manifest(src/'result.json')
    measured=m.manifest(p/'measure.json')
    doc=m.manifest(p/'result.json')
    pause=m.manifest(p/'paused.json')
    proof=doc['identity']['softlight']
    assert doc['identity']==dict(base['identity'],softlight=proof)
    assert proof['programs']==programs() and proof['parent']==digest(src/'result.json')
    assert proof['version']=='nex-softlight/1'
    assert proof['strength']==(1 if actor=='ines' else 0)
    for key,name in [('material','surface'),('closed','closed')]:
        path=HERE.parent/'prism/study'/actor/(name+'.json')
        assert digest(path)==proof['assets'][key]
        assert digest(path.with_suffix('.png'))==m.manifest(path)['png']
    assert pause['identity']==doc['identity'] and pause['frames']==doc['frames'][:43]
    assert pause['runs']==doc['runs'][:1]
    assert [(r['first'],r['count'],r['unet']) for r in doc['runs']]==[(0,43,0),(43,237,0)]
    assert doc['audio']['stems']==base['audio']['stems'] and len(doc['audio']['stems'])==4
    with tempfile.TemporaryDirectory() as work:
        t=Path(work)
        (t/'result.json').write_bytes((src/'control.json').read_bytes())
        _,_,rows,_=control(nex,t)
    assert len(doc['frames'])==len(base['frames'])==280
    changes=[]
    for i,(a,b) in enumerate(zip(base['frames'],doc['frames'])):
        assert a['role']==b['role']==rows[i,0] and a['tick']==b['tick']==i
        if a!=b:
            assert a['role']==0 and (proof['strength'] or rows[i,11]>.01)
            assert a['sha256']!=b['sha256'] and 0<b['soft_px']<704*396
            assert b==dict(a,sha256=b['sha256'],soft_px=b['soft_px'],lid_support=b['lid_support'])
            assert (b['lid_support']>0)==(rows[i,11]>.01)
            changes.append(i)
        if i in (0,158,170):
            assert digest(p/f'frame_{i:03d}.png')==b['sha256']
            if i in (158,170) and a!=b:
                with Image.open(src/f'frame_{i:03d}.png') as x,Image.open(p/f'frame_{i:03d}.png') as y:
                    assert (np.asarray(x)!=np.asarray(y)).any(axis=2).sum()==b['soft_px']
    assert 170 in changes and len(changes)==(147 if actor=='ines' else 15)
    assert digest(p/'film.mp4')==doc['exports']['film.mp4']
    video(p/'film.mp4')
    pair=doc['identity']['take']['job']['pair']
    assert pair[0]==actor and len(obs(p/'decoded.jsonl'))==280
    checked=evaluate(p,bank(actor,STUDY),pair,True)
    for k,v in checked['frames'].items():
        assert all(v[a]==measured['mp4']['frames'][k][a] for a in ('chosen','target'))
    for fmt in ('png','mp4'):
        data=measured[fmt]
        assert data['shot']==summary(data['frames'],SHOT) and data['turns']==summary(data['frames'],TURNS)
    assert measured['gaze']==gaze(nex,obs(p/'decoded.jsonl'),rows)
    before=m.manifest(src/'measure.json')['lumen']
    before['gaze']=previous['lumen']['gaze']
    result=metrics(before,measured)
    assert result['control']==previous['lumen']
    print(actor,len(changes),result)
    return result


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--kernel',action='store_true')
    a=p.parse_args()
    lids()
    print('PASS lid protection, closed surface and single lash')
    if a.kernel:
        return
    assert {f.relative_to(ARCHIVE).as_posix():digest(f) for f in ARCHIVE.rglob('*')
            if f.is_file() and f!=ARCHIVE/'manifest.json'}==m.manifest(ARCHIVE/'manifest.json')
    previous=json.loads((STUDY/'results.js').read_text().split('=',1)[1].rstrip(';\n'))
    report={k:movie(a.nex.resolve(),k,previous[k]) for k in ('ines','luz','nai')}
    assert (ARCHIVE/'results.js').read_text()=='window.portraits='+json.dumps(report,indent=2)+';\n'
    print('PASS three 43+237 sequences, 840 receipts, preserved audio, MP4 and pupil review')


if __name__=='__main__':
    main()
