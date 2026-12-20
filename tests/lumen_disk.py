"""Estimate centres of dark circular edges in actual NEX night frames.

python3 tests/lumen_disk.py NEX CONTROL CACHE OLD_TURN NEW_TURN [--delivery]

The search sees pixels and fixed lid dimensions. It never receives the
commanded gaze, a fitted shader radius or a face detector's prediction.
The score asks for radial edges, so dark lashes, asymmetric reflections
and an elliptical view can cause rejection or a false match. Always read
the paired coverage and the single-side counts alongside the errors.
"""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from creator_rgb import rgb420,SIZE
from lumen_eyes import Geometry,Image,control,digest,m
from lumen_transport import inverse,sample
from chart import full


# Half-pixel chart for search. All reported distances remain in original UV units.
Y,X=np.mgrid[-24:24.25:.5,-36:36.25:.5].astype('f')
ANGLES=np.arange(24,dtype='f')*(np.pi/12)
AXIS=np.stack([np.cos(ANGLES),np.sin(ANGLES)],-1)


def evaluate(gradient,valid,candidates):
    xy=candidates[:,None,:2]
    radius=candidates[:,None,2:3]
    coords=(2*(xy+radius*AXIS)+[72,48]).astype('f')
    g=cv2.remap(gradient,coords,None,cv2.INTER_LINEAR)
    keep=cv2.remap(valid,coords,None,cv2.INTER_LINEAR)
    # A pupil border has an outward luminance gradient. Discount weak
    # gradients, bright specks and one-sided edges such as eyelid shadows.
    d=(g*AXIS).sum(2)/np.sqrt((g*g).sum(2)+6)
    opposite=np.minimum(d[:,:12],d[:,12:])
    score=(np.maximum(d,0)**4).mean(1)
    score[(opposite>.6).sum(1)<5]=-1
    score[(keep<.99).any(1)]=-1
    return score


def detect(image,mask,w,h,R):
    image=cv2.GaussianBlur(image.astype('f'),(0,0),1.)
    gradient=np.stack(np.gradient(image)[::-1],-1)
    valid=mask.astype('f')
    yy,xx=np.mgrid[-10:11,-25:26].astype('f')
    inside=(xx/w)**2+(yy/h)**2<.8**2
    ids,r=np.meshgrid(np.arange(inside.sum()),np.linspace(.30,.55,7))
    grid=np.stack([xx[inside][ids],yy[inside][ids],R*r],-1).reshape(-1,3).astype('f')
    score=evaluate(gradient,valid,grid)
    j=score.argmax()
    if score[j]<.13:
        return None
    # Reject a competing disk and fits pinned against the radius bounds.
    far=np.linalg.norm(grid[:,:2]-grid[j,:2],axis=1)>.40*R
    if score[far].max()>.87*score[j]:
        return None
    step=np.mgrid[-1.:1.1:.25,-1.:1.1:.25,-.04:.05:.02].reshape(3,-1).T.astype('f')
    step[:,2]*=R
    refined=grid[j]+step
    best=refined[evaluate(gradient,valid,refined).argmax()]
    if best[2]<=.268*R or best[2]>=.58*R:
        return None
    return best[:2]


def challenge():
    valid=np.ones_like(X,dtype=bool)
    assert detect(X*0+80,valid,22,7,10) is None
    assert detect(X+100,valid,22,7,10) is None
    errors=[]
    for radius in (8,12,14):
        for dx,dy in [(0,0)]+[(m*c,m*s) for m in (1,2,3) for c,s in
                            ((1,0),(-1,0),(0,1),(0,-1))]:
            u,v=X-dx,Y-dy
            plain=20+60*np.clip(.5+.5*(np.hypot(u,v)-.435*radius),0,1)
            shadow=np.clip(.85+.021*X+.043*Y,.42,1.3)
            glint=190*np.exp(-.5*((u+.15*radius)**2+(v+.15*radius)**2)/(.095*radius)**2)
            for image in (plain,plain*shadow+glint):
                centre=detect(image,valid,22,7,radius)
                assert centre is not None
                errors.append(float(np.linalg.norm(centre-[dx,dy])))
    assert len(errors)==78 and max(errors)<.5
    return dict(trials=len(errors),max_error=max(errors))


def frames(turn,doc,active,delivery):
    movie=turn/'film.mp4'
    assert digest(movie)==doc['exports']['film.mp4']
    if not delivery:
        for k in np.flatnonzero(active):
            path=turn/f'frame_{k:03d}.png'
            assert digest(path)==doc['frames'][k]['sha256']
            with Image.open(path) as im:
                assert im.size==(704,396) and im.mode=='RGB'
                yield k,np.asarray(im.convert('L'),dtype='f')
        return
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-c:v','h264',
         '-protocol_whitelist','file','-f','mov','-i',movie,'-map','0:v:0','-threads','1',
         '-fps_mode','passthrough','-pix_fmt','+yuv420p','-f','rawvideo','pipe:1']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as decoder:
        try:
            for k in range(len(active)):
                data=decoder.stdout.read(SIZE*3//2)
                assert len(data)==SIZE*3//2
                if active[k]:
                    yield k,np.asarray(Image.fromarray(rgb420(data)).convert('L'),dtype='f')
            assert not decoder.stdout.read(1) and decoder.wait(timeout=30)==0
        except BaseException:
            decoder.kill()
            raise


def summary(rows):
    count=[sum(r[i] is not None for r in rows) for i in range(2)]
    paired=[r for r in rows if None not in r]
    return dict(total=len(rows),detected=count,paired=len(paired),missing=len(rows)-len(paired),
                mean=np.mean(paired,axis=0).tolist() if paired else None,
                median=np.median(paired,axis=0).tolist() if paired else None)


def measure(nex,source,cache,turns,delivery):
    docs=[m.manifest(p/'result.json') for p in turns]
    old,new=[doc['identity'] for doc in docs]
    assert old==dict(new,continuity=old['continuity'])
    a,b=[i['continuity'] for i in (old,new)]
    assert a['version']==b['version']=='nex-eyes/1'
    assert all(a[key]==b[key] for key in ('parent','frames','control','input'))
    assert a['control']==digest(source/'result.json')
    base,specs,rows,_=control(nex.resolve(),source)
    actor=old['lumen']['actor']
    assert actor==old['take']['job']['pair'][0]
    active=(rows[:,0]==0)&(rows[:,11]<.05)
    for doc in docs:
        assert len(doc['frames'])==len(rows)==280
        assert all(f['tick']==k and f['role']==rows[k,0] and f['yaw']==rows[k,1]
                   for k,f in enumerate(doc['frames']))
    chart=Geometry(nex.resolve(),cache,base['identity'],specs,0,old['lumen']['subject'])
    groups={s:[] for s in ('FL','FR','TL','TR')}
    try:
        films=[frames(p,d,active,delivery) for p,d in zip(turns,docs)]
        for (k,before),(tick,after) in zip(*films,strict=True):
            assert k==tick
            row=rows[k]
            uv=full(chart.sample(row)[...,:2])
            for j,(x,y,w,h,t) in enumerate(chart.rig['eyes']):
                c,s=np.cos(t),np.sin(t)
                mesh=np.stack([x+c*X-s*Y,y+s*X+c*Y],-1).astype('f')
                q,valid=inverse(uv,mesh)
                radius=chart.style['eyes'][j][2]
                centres=[detect(sample(image,q),valid,w,h,radius) for image in (before,after)]
                # Compare to the commanded point only after BOTH fits are finished.
                target=1.14*w*row[44+3*j:46+3*j]
                key=('T' if abs(row[1])>=15 else 'F')+'LR'[j]
                groups[key].append([None if z is None else float(np.linalg.norm(z-target))
                                    for z in centres])
    finally:
        chart.close()
    assert [len(d) for d in groups.values()]==[68,68,64,64]
    return dict(actor=actor,medium='mp4' if delivery else 'png',units='neutral UV px',
                source=[digest(p/'result.json') for p in turns],nex=digest(nex),
                groups={k:summary(v) for k,v in groups.items()},
                all=summary([d for group in groups.values() for d in group]))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('nex','control','cache','before','after'):
        p.add_argument(field,type=Path)
    p.add_argument('--delivery',action='store_true')
    a=p.parse_args()
    test=challenge()
    result=measure(a.nex,a.control,a.cache,(a.before,a.after),a.delivery)
    print(json.dumps(dict(result,challenge=test),separators=(',',':'),allow_nan=False))
