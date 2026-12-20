"""Independent iris targets, adversarial apertures and decoded image-pair checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from acting_movie import read,sha,picture,frames,wav,stream,decode
from performance import identity,matte,rigged_head,fingerprint
from registration import PROGRAM
from nocturne import full
from transport import Volume


def probes(exe):
    # Synthetic measurement charts. The generating parameters are independent
    # of the fitted centres and contain neither cool pigment nor known seeds.
    left,right=112,187
    eyes=[[x,150,13,5,0] for x in (left,right)]
    prior=[[x,150,6.5] for x in (left,right)]
    Y,X=np.mgrid[:512,:512]+.5
    def chart(xs):
        p=np.full((512,512,3),[209,182,159],dtype=np.uint8)
        for x in xs:
            r=np.hypot(X-x,Y-150)
            p[r<6.3]=[87,55,34]
            p[r<3]=[22,13,10]
            p[(X-x-2)**2+(Y-149)**2<1.25]=248
        p[np.abs(Y-150)>4]=[160,88,49]
        p[(Y>144)&(Y<146)]=[34,22,16]
        return p
    ok=chart([left+3,right+9])
    stripe=chart([])
    stripe[149:151,:]=8
    dark=chart([])
    dark[145:155,:]=25
    # Two separate matching peaks around the left prior are ambiguous.
    cases=[(ok,1),(chart([]),0),(chart([left+3]),0),(stripe,0),(dark,0),
           (chart([left-10,left+10,right]),0),(chart([left-9,right+9]),0)]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        def run(p,mode,pair,valid=True):
            Image.fromarray(p).save(work/'subject.png')
            (work/'pair.json').write_text(json.dumps(pair))
            proc=subprocess.run([exe,mode,PROGRAM],cwd=work,capture_output=True,timeout=90)
            assert (proc.returncode==0)==valid,proc.stderr[:160]
            return proc.stdout
        for i,(frame,accepted) in enumerate(cases):
            data=run(frame,'run',[eyes,prior])
            assert data==run(frame,'interpret',[eyes,prior])
            lines=data.splitlines()
            assert len(lines)==3 and lines[-1]==str(accepted).encode(),(i,data)
            if accepted:
                observed=np.array([np.fromstring(row[1:-1],sep=' ') for row in lines[:2]])
                assert observed.shape==(2,6) and np.isfinite(observed).all()
                assert np.max(abs(observed[:,:2]-[[left+3,150],[right+9,150]]))<1.5
                assert np.max(abs(observed[:,2]-6.3))<1.5
        bad=[[],[eyes,[]],[eyes,[[0,0,6],prior[1]]],[[[112,150,0,5,0],eyes[1]],prior],
             [eyes,[[left,150,30],prior[1]]],[[[112,150,13,5,2],eyes[1]],prior]]
        for mode in ('run','interpret'):
            for pair in bad:
                run(ok,mode,pair,False)
            run(ok[:340],mode,[eyes,prior],False)
    return dict(cases=len(cases),engines=2,invalid_per_engine=len(bad)+1)


def pair_check(exe,source,base,film):
    old,new=[read(d/'result.json') for d in (base,film)]
    for key in ('stages','programs','source','plan','timing','parent','alignment','cue',
                'rain','side','volume','eyelid','reflections','minimum_step','backend'):
        assert old[key]==new[key],key
    assert new['source']==sha(source/'result.json') and new['programs']==fingerprint(exe)
    assert old['iris'] is None and new['iris']['applied'] and new['iris']['status']=='bilateral'
    assert old['audio']['stems']==new['audio']['stems']
    assert stream(film/'film.mp4','0:a','adts')==stream(base/'film.mp4','0:a','adts')
    plan=new['plan']
    n=plan['frames']
    for path,doc in ((base,old),(film,new)):
        frames(path,doc,n)
        wav(path,doc,n,plan['accent'])
    _,_,_,_,scene,target=identity(SimpleNamespace(nex=exe,source=source))
    rig=target[2]
    head,protect=rigged_head(rig,matte(exe,scene))
    model=Volume(head,protect,source/'assets/actor/subject.png')
    old_eyes=old['alignment']['original']
    centres=new['iris']['centres']
    before=np.asarray(old_eyes)[:,:2]
    after=np.asarray(centres)[:,:2]
    shifts=np.linalg.norm(after-before,axis=1)
    j=int(shifts.argmax())
    assert shifts[j]>.60*old_eyes[j][2]
    visible=[]; closed=[]; area=[]; gains=[]; dim=[]; limits=[]
    for k,(a,b) in enumerate(zip(old['frames'],new['frames'],strict=True)):
        for field in ('controls','signal','tick','step'):
            assert a[field]==b[field]
        row=a['controls']
        if row[8]>=.86:
            assert a['sha256']==b['sha256']
            closed.append(k)
            continue
        uv,_,_=model.project(b['signal'][4],np.array(new['volume']['motion'][k]))
        assert hashlib.sha256(uv.tobytes()).hexdigest()==new['volume']['maps'][str(k)]
        xx,yy=full(uv).transpose(2,0,1)
        colours=[]
        for path in (base,film):
            with Image.open(picture(path,k)) as im:
                assert im.size==(512,512)
                colours.append(np.asarray(im.convert('RGB')))
        diff=np.any(colours[0]!=colours[1],axis=2)
        valid=np.zeros_like(diff)
        for x,y,w,h,roll in rig['eyes']+new['iris']['apertures']:
            u=(xx-x)*np.cos(roll)+(yy-y)*np.sin(roll)
            v=(yy-y)*np.cos(roll)-(xx-x)*np.sin(roll)
            valid|=(np.abs(u)<w)&(np.abs(v)<1.5*h)
        assert not np.any(diff&~valid)
        area.append(int(diff.sum()))
        if row[8]>.10:
            continue
        assert diff.any()
        visible.append(k)
        # Independent image measurement. Follow the old spot and the new
        # centre through the same inverse grid. A bright glint is an outlier.
        w,roll=rig['eyes'][j][2::2]
        yaw,pitch=np.deg2rad(row[:2])
        c,s=np.cos(roll),np.sin(roll)
        dx,dy=1.14*w*np.sin([yaw,pitch])
        offsets=[c*dx-s*dy,s*dx+c*dy]
        levels=[]
        for x,y in (before[j]+offsets,after[j]+offsets):
            disc=(xx-x)**2+(yy-y)**2<2.5**2
            assert disc.any()
            levels.append([float(np.median(image[disc].mean(axis=1))) for image in colours])
        gains.append(levels[0][1]-levels[0][0])
        dim.append(levels[1][0]-levels[1][1])
        limits.append(levels[0][1]-levels[1][1])
    assert closed and len(visible)>n*.7 and max(area)<2400
    assert np.median(gains)>0 and np.median(dim)>0 and np.median(limits)>0
    assert not (set(visible)&(set(old['reused'])|set(new['reused'])))
    assert sorted(old['reused']+new['reused'])==closed
    return dict(frames=n,closed=closed,visible=len(visible),centres=centres,
                old=old_eyes,subject=sha(source/'assets/actor/subject.png'),
                max_changed_pixels=max(area),off_eye_changes=0,eye=j,
                old_spot_median_gain=float(np.median(gains)),
                new_centre_median_drop=float(np.median(dim)),
                brighter_old_spot=int(np.sum(np.array(limits)>0)),
                film=sha(film/'film.mp4'),control=sha(base/'film.mp4'),
                stems=new['audio']['stems'],decode=decode(film,n))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--compare',nargs=3,type=Path,metavar=('SOURCE','BASE','FILM'))
    args=p.parse_args()
    exe=args.nex.resolve()
    print(json.dumps(pair_check(exe,*args.compare) if args.compare else probes(exe),separators=(',',':')))
