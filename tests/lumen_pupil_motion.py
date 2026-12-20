"""Screen-space diagnostic for paired ./ojos revisions of the frozen night takes.

    python3 tests/lumen_pupil_motion.py eyes/turn cornea/turn
    python3 tests/lumen_pupil_motion.py eyes/turn cornea/turn --projection NEX CONTROL CACHE

Keep the gaze-target gates in lumen_eyes_review. Here a measurement is a
Vision landmark, not the physical centre of an eye. Subtracting the eyelid
centroid measures common motion, without assigning a cause. Each pair in
the result lists [before, after]. Pixel contrast is independent of Vision.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from encounter_measure import obs
from lumen_eyes import HERE,Geometry,Image,control,digest,m
from chart import full
from creator_rgb import rgb420,SIZE


def inspect(turn):
    doc=m.manifest(turn/'result.json')
    link=doc['identity']['continuity']
    assert link['version']=='nex-eyes/1' and len(doc['frames'])==280
    for k,f in enumerate(doc['frames']):
        assert f['tick']==k and digest(turn/f'frame_{k:03d}.png')==f['sha256']
    hashes={key:digest(turn/name) for key,name in (
        ('receipt','result.json'),('film','film.mp4'),('png','obs.jsonl'),('mp4','decoded.jsonl'))}
    assert hashes['film']==doc['exports']['film.mp4']
    return doc,hashes


def schedule(docs,base):
    old,new=[d['identity'] for d in docs]
    a,b=[d['continuity'] for d in (old,new)]
    assert old==dict(new,continuity=a)
    assert all(a[k]==b[k] for k in ('parent','input','frames','control'))
    assert old['take']['job']['cuts']==[82,146,211]
    actor=old['lumen']['actor']
    assert actor==old['take']['job']['pair'][0]
    # Pin the open-eye selection to the published control, before
    # consulting any landmark from the candidate.
    masks=[]
    for key in ('png','mp4'):
        files=sorted((HERE/'measurements/eyes').glob('*-'+key+'.json'))
        record,=[d for d in map(m.manifest,files) if d['video'][1]==base['film']]
        assert record['observed'][1]==base[key] and record['actor']==actor
        assert [r[0] for r in record['rows']]==list(range(280))
        masks.append([r[1] for r in record['rows']])
    assert masks[0]==masks[1]
    mask=np.asarray(masks[0])
    assert np.array_equal(np.bincount(mask),[148,68,64])
    for k,(p,q) in enumerate(zip(*(d['frames'] for d in docs))):
        assert p['role']==q['role']==int(82<=k<146 or k>=211)
        assert p['yaw']==q['yaw'] and p['eyes']['input']==q['eyes']['input']
        if mask[k]:
            assert p['role']==0 and mask[k]==1+int(abs(p['yaw'])>=15)
    return mask


def track(path,mask):
    shots=obs(path)
    assert sorted(shots)==list(range(280))
    out=np.full((280,2,2,2),np.nan)
    for k in np.flatnonzero(mask):
        face=shots[k]
        assert face,(path,k)
        for j,side in enumerate(('left','right')):
            for s,part in enumerate(('Pupil','Eye')):
                xy=np.asarray(face[side+part],dtype=float)
                assert xy.shape==((1 if s==0 else 6),2) and np.all((0<=xy)&(xy<=1))
                out[k,j,s]=xy.mean(0)
    return out


def drift(pair):
    # Inputs are normalized screen points. The signed vector identity
    # delta pupil = delta lid + residual holds before taking lengths.
    diff=(pair[1]-pair[0]).reshape(-1,2,2)*[704,396]
    p,lid=diff[:,0],diff[:,1]
    residual=p-lid
    power=float((p*p).sum())
    # Use squared lengths, not a ratio of mean distances. A negative
    # fraction means that subtracting the eyelid motion made things worse.
    removed=1-float((residual*residual).sum())/power if power else None
    avg=lambda a:float(np.linalg.norm(a,axis=1).mean())
    return dict(n=len(p),moved=int(np.any(p!=0,axis=1).sum()),
                pupil_px=avg(p),lid_px=avg(lid),residual_px=avg(residual),
                removed_energy=removed)


def motion(pair,mask):
    # Match gaze.nex on the 65-frame return shot. Never span a blink or cut.
    valid=np.convolve((mask[146:211]>0).astype(int),[1,1,1],mode='valid')==3
    indices=np.flatnonzero(valid)+146
    assert len(indices)==56
    relative=pair[:,:,:,0]-pair[:,:,:,1]
    offsets=np.rint(relative*[704000,396000])
    delta=np.diff(offsets,n=2,axis=1)[:,indices]
    power=np.sum(delta**2,axis=(2,3))
    return dict(triples=len(indices),rms_px=(np.sqrt(power.mean(1)/2)/1000).tolist(),
                peak_tick=(indices[power.argmax(1)]+1).tolist())


def probes(uv,rig,style,row):
    # Head-space target from the two commanded rays, not from the
    # renderer's shader, fitted highlights or measured landmarks.
    samples=[]
    for j,(x,y,r,_,t) in enumerate(rig['eyes']):
        radius=style['eyes'][j][2]
        cx,cy=row[44+3*j:46+3*j]*1.14*r
        c,s=np.cos(t),np.sin(t)
        i,k=np.nonzero((abs(uv[...,0]-x)<1.3*r)&(abs(uv[...,1]-y)<1.3*r))
        dx,dy=uv[i,k,0]-x,uv[i,k,1]-y
        u=(c*dx+s*dy-cx)/radius
        v=(c*dy-s*dx-cy)/radius
        for offset in (-.72,0.,.72):
            selected=(u-offset)**2+v*v<=.25**2
            assert selected.sum()>=3,'insufficient pupil support'
            samples.append((i[selected],k[selected]))
    return samples


def contrast(rgb,groups):
    # A positive margin means the commanded point is darker than BOTH
    # flanks. This is a local luminance test, not an iris locator.
    values=np.array([np.median(rgb[ij]@[.299,.587,.114]) for ij in groups]).reshape(2,3)
    return np.minimum(values[:,0],values[:,2])-values[:,1]


def video(path,probes_by_tick):
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-c:v','h264',
         '-protocol_whitelist','file','-f','mov','-i',path,'-map','0:v:0','-threads','1',
         '-fps_mode','passthrough','-pix_fmt','+yuv420p','-f','rawvideo','pipe:1']
    result=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as decoder:
        try:
            for k in range(280):
                data=decoder.stdout.read(SIZE*3//2)
                assert len(data)==SIZE*3//2
                if k in probes_by_tick:
                    result.append(contrast(rgb420(data),probes_by_tick[k]))
            assert not decoder.stdout.read(1) and decoder.wait(timeout=30)==0
        except BaseException:
            decoder.kill()
            raise
    return result


def pixels(projection,turns,identity,mask):
    nex,source,cache=projection
    assert digest(source/'result.json')==identity['continuity']['control']
    base,specs,rows,_=control(nex.resolve(),source)
    assert np.array_equal((rows[:,0]==0)&(rows[:,11]<.05),mask>0)
    chart=Geometry(nex.resolve(),cache,base['identity'],specs,0,identity['lumen']['subject'])
    try:
        patches={k:probes(full(chart.sample(rows[k])[...,:2]),chart.rig,chart.style,rows[k])
                 for k in np.flatnonzero(mask)}
    finally:
        chart.close()
    for turn in turns:
        png=[]
        for k,groups in patches.items():
            with Image.open(turn/f'frame_{k:03d}.png') as im:
                assert im.mode=='RGB' and im.size==(704,396)
                png.append(contrast(np.asarray(im),groups))
        yield png,video(turn/'film.mp4',patches)


def measure(turns,projection=None):
    docs,hashes=zip(*(inspect(p) for p in turns))
    mask=schedule(docs,hashes[0])
    identity=docs[0]['identity']
    report=dict(actor=identity['lumen']['actor'],source=hashes)
    for key,file in (('png','obs.jsonl'),('mp4','decoded.jsonl')):
        pair=np.stack([track(root/file,mask) for root in turns])
        report[key]=dict(all=drift(pair[:,mask>0]),turn=drift(pair[:,mask==2]),
                         return_shot=motion(pair,mask))
    if projection:
        values=np.asarray(list(pixels(projection,turns,identity,mask)))
        assert values.shape==(2,2,132,2)
        report['projection']=digest(projection[0])
        for j,key in enumerate(('png','mp4')):
            mrg=values[:,j]
            report[key]['centre']=dict(darker=(mrg>0).sum((1,2)).tolist(),
                                        margin=mrg.mean((1,2)).tolist())
    return report


def challenge():
    # A one-pixel shared translation must cancel. An impulse on the
    # left pupil alone contributes 1, -2, 1 on the three neighbouring ticks.
    mask=np.ones(280)
    mask[169:174]=0
    pair=np.zeros((2,280,2,2,2))
    pair[1,...,0]=1/704
    assert drift(pair)['removed_energy']==1
    pair[1,154,0,0,0]+=1/704
    pair[1,170,0,0,0]=1
    jitter=motion(pair,mask)
    assert jitter['peak_tick'][1]==154
    assert abs(jitter['rms_px'][1]-(3/56)**.5)<1.e-12
    # Analytic target and a displaced pupil on a flat chart. The
    # background alone cannot count as a positive dark centre.
    y,x=np.mgrid[:32,:96]
    rig={'eyes':[(24,16,20,7,0),(72,16,20,7,0)]}
    style={'eyes':[(24,16,10),(72,16,10)]}
    groups=probes(np.stack([x,y],-1),rig,style,np.zeros(50))
    rgb=np.full((32,96,3),100)
    assert not contrast(rgb,groups).any()
    for cx in (24,79):
        rgb[(x-cx)**2+(y-16)**2<=16]=10
    assert np.allclose(contrast(rgb,groups),[90,-90],rtol=0,atol=1.e-12)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('--projection',type=Path,nargs=3,metavar=('NEX','CONTROL','CACHE'))
    a=p.parse_args()
    challenge()
    print(json.dumps(measure((a.before,a.after),a.projection),separators=(',',':'),allow_nan=False))
