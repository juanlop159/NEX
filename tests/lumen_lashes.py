"""Independent checks on the NEX blink track and two otherwise identical jobs."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes import HERE, Geometry, audio, control, digest, m
from lumen_rgb import raw, read, receipt, source, table
from chart import content, full
from eyelid import schedule
from lashes import trace
from types import SimpleNamespace


def verify_track(nex,rows):
    actual=schedule(nex,rows,lashes=True)
    assert np.array_equal(actual,schedule(nex,rows,'interpret',lashes=True))
    for k,(rest,peak,phase,top,base,arc) in enumerate(actual):
        blink,smile=rows[k,[11,14]]
        u=np.clip((blink-.04)/.86,0,1)
        assert abs(phase-(3*u*u-2*u**3))<1e-12
        assert abs(arc-(phase-.35*phase*(1-phase)))<1e-12
        assert abs(top-(-1+.21*smile-.24*phase)*(1-phase))<1e-12
        assert abs(base-(1-.55*smile)*(1-phase))<1e-12
        if blink<=.04:
            assert rest==peak==-1
        else:
            left=max(i for i in range(k) if rows[i,11]<=.04)
            right=min(i for i in range(k+1,len(rows)) if rows[i,11]<=.04)
            assert np.all(rows[left:right+1,0]==rows[k,0])
            assert rest==left and peak==left+1+np.argmax(rows[left+1:right,11])
            assert rows[int(peak),11]>=.9
    return actual


def tests(nex):
    rows=np.zeros((14,15))
    rows[7:,0]=1
    rows[:,11]=[.04,.51,1,1,.33,.08,0,0,0,.6,.9,0,0,0]
    rows[:,14]=np.linspace(0.,1.,len(rows))
    verify_track(nex,rows)
    for col,k,value in [(0,0,1),(0,6,1),(0,3,1),(11,10,.89),(11,2,1.1),
                        (11,6,.05),(14,0,-.01),(11,13,1)]:
        bad=rows.copy()
        bad[k,col]=value
        for mode in ('run','interpret'):
            try:
                schedule(nex,bad,mode,lashes=True)
            except subprocess.CalledProcessError:
                continue
            raise AssertionError((mode,col,k,value))
    # A dark brow above a smooth lid cannot become the new seam.
    flat=np.full((102,121,3),110,'f')
    blank=SimpleNamespace(rgb=flat,valid=np.ones(flat.shape[:2],'f'))
    brow=flat.copy()
    brow[20:27]=0
    curve,profile=trace(SimpleNamespace(rgb=brow,valid=blank.valid),blank)
    assert .85<curve[60]<1.5 and np.all(profile==0)
    assert np.array_equal(trace(blank,blank)[0],curve)
    print(json.dumps(dict(engines=2,rejections=16,flat=True)))


def host(archive):
    reference=HERE/'measurements'
    original=table(reference/'sight-study','score.sha256')
    expected=original.copy()
    rows=(reference/'lash-study/closed.sha256').read_text().splitlines()
    assert len(rows)==15
    for line in rows:
        sha,name=line.split()
        i=int(name[6:9])
        assert name==f'frame_{i:03d}.png' and expected[i]==original[i]!=sha
        expected[i]=sha
    failures={}
    for name,gold in [('base.sha256',original),('rgb.sha256',expected)]:
        actual=table(archive,name)
        failures[name]=[k for k in range(280) if actual[k]!=gold[k]]
    print(json.dumps(dict(compared=560,different=failures)))
    assert not any(failures.values())


def checks(nex,ordinary,new,ctrl,cache,media,checkpoint,pairs):
    a,b=ordinary/'turn',new/'turn'
    before,after=receipt(a),receipt(b)
    x,y=[doc['identity']['continuity'] for doc in (before,after)]
    assert 'pestanas' not in x and y['pestanas'] is True
    assert source(before)==source(after) and y['nex']==digest(nex)
    assert dict(before['identity'],continuity=y)==after['identity']
    programs=dict(x['programs'])
    for name in ('lash.nex','lashes.py','chart.py','light.py'):
        programs[name]=digest(HERE/name)
    assert dict(x,programs=programs,pestanas=True)==y
    assert all(run['unet']==0 for run in after['runs'])
    if checkpoint:
        cp=m.manifest(checkpoint)
        assert cp['identity']==after['identity'] and cp['frames']==after['frames'][:71]
        assert cp['runs']==after['runs'][:1]
        assert [(r['first'],r['count']) for r in after['runs']]==[(0,71),(71,209)]
    info,specs,rows,_=control(nex,ctrl)
    assert y['control']==digest(ctrl/'result.json')
    assert info['identity']['rows']==after['identity']['rows']
    role=after['identity']['take']['job']['pair'].index(after['identity']['lumen']['actor'])
    track=verify_track(nex,rows)
    ticks=[k for k,row in enumerate(rows) if row[0]==role and row[11]>.04]
    centers=sorted({int(track[k,1]) for k in ticks})
    assert ticks and centers
    chart=Geometry(nex,cache,info['identity'],specs,role,after['identity']['lumen']['subject'])
    changed={}
    try:
        with tempfile.TemporaryDirectory() as td:
            if y['input']=='decoded-h264':
                from creator_rgb import decode
                decode(media/'film.mp4',td)
                originals=Path(td)
            else:
                assert y['input']=='rgb'
                originals=media
            hashes=[]
            for k,(old,item) in enumerate(zip(before['frames'],after['frames'])):
                original=originals/f'frame_{k:03d}.png'
                oldrgb,rgb=raw(a,before,k),raw(b,after,k)
                hashes.append(digest(original))
                assert item['eyes']['input']==old['eyes']['input']==hashes[-1]
                assert item==dict(old,sha256=item['sha256'],eyes=dict(old['eyes'],changed=item['eyes']['changed']))
                if k not in ticks:
                    assert item==old and np.array_equal(oldrgb,rgb)
                    continue
                delta=(read(original)!=rgb).any(-1)
                assert int(delta.sum())==item['eyes']['changed']>0
                assert np.any(oldrgb!=rgb)
                uv=full(chart.sample(rows[k])[...,:2])
                covered=np.zeros_like(delta)
                counts=[]
                for cx,cy,r,h,theta in chart.rig['eyes']:
                    # Invert the local rotation independently of Patch.local.
                    dx,dy=uv[...,0]-cx,uv[...,1]-cy
                    u=(dx*np.cos(theta)+dy*np.sin(theta))/r
                    v=(dy*np.cos(theta)-dx*np.sin(theta))/h
                    support=(np.abs(u)<1.17)&(v> -1.99)&(v<2.45)
                    covered|=support
                    counts.append(int((support&delta).sum()))
                assert min(counts)>0 and not np.any(delta&~covered)
                if rows[k,11]>=.90:
                    assert old['eyes']['changed']==0
                changed[k]=counts
            assert content(hashes)==y['frames']
    finally:
        chart.close()
    assert before['audio']['stems']==after['audio']['stems']==info['audio']['stems']
    for name,sha in after['audio']['stems'].items():
        assert digest(a/(name+'.wav'))==digest(b/(name+'.wav'))==digest(media/(name+'.wav'))==sha
    assert audio(a/'film.mp4')==audio(b/'film.mp4')==audio(media/'film.mp4')
    if pairs:
        from lumen_moment import audit
        for k in centers:
            for variant,turn in [('base',a),('pestanas',b)]:
                audit(nex,pairs/str(k)/variant,turn,ctrl,str(k),20)
    print(json.dumps(dict(changed=changed,identical=len(rows)-len(ticks),centers=centers,
                          stems=len(after['audio']['stems']),aac=True,pcm=True,unet=0)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--jobs',nargs=5,type=Path,metavar=('BASE','NEW','CTRL','CACHE','MEDIA'))
    mode.add_argument('--host',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--pairs',type=Path)
    args=p.parse_args()
    if args.jobs:
        checks(args.nex.resolve(),*args.jobs,args.checkpoint,args.pairs)
    elif args.host:
        host(args.host)
    else:
        tests(args.nex.resolve())
