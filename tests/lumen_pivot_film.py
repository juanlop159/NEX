"""Track the same 3D chin vertices in two actual performances, without the pivot lookup."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lumen_eyes import Chart,HERE,ROOT,audio,control,digest
from lumen_rgb import raw,receipt
from master import verify
from chart import WEIGHTS


def projection(body,row):
    # Project the mesh directly, independently of its fallback texture.
    x,y,z,arc,_=body.head
    keep=(y>body.lip+.23)&(y<body.lip+.54)&(abs(arc)<.58)
    x,y,z=[a[keep] for a in (x,y,z)]
    yaw,pitch,roll,cam=np.deg2rad(row[[1,34,35,24]])
    u=x*np.cos(yaw)+z*np.sin(yaw)
    v=(y-.42)*np.cos(pitch)+(z*np.cos(yaw)-x*np.sin(yaw))*np.sin(pitch)
    x=u*np.cos(roll)-v*np.sin(roll)+row[36]
    y=u*np.sin(roll)+v*np.cos(roll)+row[37]+.42
    a,b=body.mesh.screen(x,y)
    a-=384+row[22]
    b-=240+row[23]
    i=351.5+row[21]*(np.cos(cam)*a-np.sin(cam)*b)
    j=197.5+row[21]*(np.cos(cam)*b+np.sin(cam)*a)
    return np.column_stack([i,j]).astype('f')


def samples(rgb,xy):
    # A normalized residual also reports contrast, as blurring alone
    # would lower the raw difference. Exclude a full filter radius at edges.
    y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    lo=cv2.GaussianBlur(y,(0,0),1.25)
    mid=lo-cv2.GaussianBlur(y,(0,0),4)
    return cv2.remap(mid,xy[:,None,:],None,cv2.INTER_LINEAR).ravel()


def residual(sequence):
    contrast=np.array([np.sqrt(((a*a+b*b)*.5).mean()) for a,b in sequence])
    error=np.array([np.sqrt(((a-b)**2).mean()) for a,b in sequence])
    assert np.all(contrast>0)
    return dict(pairs=len(sequence),contrast=float(contrast.mean()),
                rms=float(error.mean()),relative=float((error/contrast).mean()))


def audit(a):
    ref,specs,rows,_=control(a.nex,a.scene/'scene/control')
    paths=[a.baseline/'final',a.pivot/'final']
    docs=[receipt(p) for p in paths]
    show=docs[1]
    old,new=[d['identity'] for d in docs]
    assert 'pivot' not in old and new['script']==digest(ROOT/'actuar')
    for key in ('original','directed','compiler','arc'):
        assert old.get(key)==new.get(key),key
    # Repeated passes can have distinct execution times and program
    # revisions. Authenticate each receipt and compare actual source frames.
    assert old['directed'] and new['reaction']['program']==digest(HERE/'reaction.nex')
    if 'reaction' in old:
        assert old['reaction']==new['reaction']
    for key,name in [('eyes','ojos/turn'),('jaw','menton')]+([('whole','entero')] if 'arc' in new else []):
        folders=[p/name for p in (a.baseline,a.pivot)]
        if key=='whole' and a.entero:
            folders[1]=a.entero
        for p,d in zip(folders,(old,new),strict=True):
            assert d[key]==digest(p/'result.json')
        one,two=map(receipt,folders)
        if key!='eyes':
            assert one['identity']==two['identity']
        assert [f['sha256'] for f in one['frames']]==[f['sha256'] for f in two['frames']]
    assert new['compiler']==digest(a.nex) and new['original']==digest(a.scene/'scene/control/result.json')
    assert new['pivot']==dict(version='nex-pivot/1',role=1,decoder=WEIGHTS['taesd_decoder'],
                              programs={p:digest(HERE/p) for p in ('pivot.nex','pivot.py')})
    chart=Chart(a.nex,a.cache,ref['identity'],specs,1)
    changed=[]
    distance=[]
    totals=[]
    prev=None
    samples_by_pass=[[],[]]
    try:
        for k,row in enumerate(rows):
            left,right=[raw(p,d,k) for p,d in zip(paths,docs)]
            for d in docs:
                f=d['frames'][k]
                assert f['role']==row[0] and f['yaw']==row[1]
            mask=(left!=right).any(-1)
            if mask.any():
                assert row[0]==1 and row[1]!=0,k
                # A separate inverse camera bound guards eyes and collar.
                j,i=np.nonzero(mask)
                c,s=np.cos(np.deg2rad(row[24])),np.sin(np.deg2rad(row[24]))
                x,y=(i-351.5)/row[21],(j-197.5)/row[21]
                u,v=chart.body.local(384+c*x+s*y+row[22],240+c*y-s*x+row[23])
                offset=v-chart.body.lip-row[37]
                assert offset.min()>-.12 and offset.max()<.78 and abs(u-row[36]).max()<1.33,k
                changed.append(k)
                totals.append(len(i))
                distance.append(int(j.min()))
            if row[0]!=1 or abs(row[1])<15:
                prev=None
                continue
            xy=projection(chart.body,row)
            ok=((xy>12)&(xy<[691,383])).all(1)
            obs=[samples(rgb,xy) for rgb in (left,right)]
            if prev is not None and rows[k-1,26]==row[26]:
                both=ok & prev[0]
                assert both.sum()>=50
                for l,r,out in zip(prev[1],obs,samples_by_pass,strict=True):
                    # Equal weight for each valid pair, even near the frame edge.
                    out.append((l[both],r[both]))
            prev=ok,obs
    finally:
        chart.close()
    valid=np.flatnonzero((rows[:,0]==1)&(rows[:,1]!=0)).tolist()
    assert show['audit']['pivot']==dict(replay=valid,changed=changed)
    assert changed and show['audit']['unet']==0
    assert docs[0]['audio']['stems']==show['audio']['stems']==ref['audio']['stems']
    for name,h in ref['audio']['stems'].items():
        assert digest(paths[1]/(name+'.wav'))==h
    assert audio(paths[0]/'film.mp4')==audio(paths[1]/'film.mp4')
    film=paths[1]/'master.mkv'
    assert show['master']==dict(verify(film,paths[1],show['frames'],paths[1]/'resonance.wav'),sha256=digest(film))
    return dict(changed=len(changed),replayed=len(valid),pixels=sum(totals),first=min(distance),
                baseline=residual(samples_by_pass[0]),pivot=residual(samples_by_pass[1]))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','scene','baseline','pivot','cache'):
        p.add_argument(name,type=Path)
    p.add_argument('--entero',type=Path,help='reused unrestricted pivot source')
    args=p.parse_args()
    args.nex=args.nex.resolve()
    print(json.dumps(audit(args)))
