"""Verify profile lighting independently of the eye solver and the codec."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from lumen_eyes import ROOT,HERE,audio,clock,digest
from lumen_rgb import raw,receipt,key
from ocular import Geometry,inspect_take,packets
from chart import full
from flag import fringe,schedule


def check(exe,rows):
    for level in (1,65,100):
        flags=schedule(exe,rows,level)
        assert np.array_equal(flags,schedule(exe,rows,level,'interpret'))
        yaw=rows[:,1]
        assert np.all(flags[abs(yaw)<=6,6]==0)
        assert np.all(flags[abs(yaw)>6,0]*yaw[abs(yaw)>6]<0)
        assert np.allclose(flags[:,1],1.14*flags[:,6])
        assert np.allclose(np.linalg.norm(flags[:,2:5],axis=1),1)
        assert np.all((flags[:,6]>=0)&(flags[:,6]<=level/100))
        assert np.isclose(np.max(flags[:,6]),level/100)
    for level in (0,101,True,-1,1.2):
        try:
            schedule(exe,rows,level)
        except ValueError:
            continue
        raise AssertionError('invalid light accepted')
    # Reject a malformed track in the two NEX engines, not just in Python.
    for index,value in ((1,41),(18,-.1),(16,2),(17,-1.4)):
        case=rows[:1].copy()
        case[0,index]=value
        for mode in ('run','interpret'):
            try:
                schedule(exe,case,100,mode)
            except subprocess.CalledProcessError:
                continue
            raise AssertionError('invalid pose accepted')
    plane=np.full((72,72),64,'f')
    stripe=plane+15*np.sin(np.arange(72,dtype='f')*2*np.pi/3)
    assert np.max(abs(fringe(plane)))==0 and np.max(abs(fringe(stripe.T)))<.001
    assert np.std((stripe-fringe(stripe))[6:-6,6:-6])<.15*np.std(stripe)


def band(a):
    # Fixed 64x64 beard ROI, centred at (493,293), same taper on both.
    lum=a[261:325,461:525].astype('f')@np.array([.299,.587,.114],'f')
    window=np.hanning(64)
    spectrum=abs(np.fft.fft2((lum-lum.mean())*np.outer(window,window)))**2
    x,y=np.meshgrid(np.fft.fftfreq(64),np.fft.fftfreq(64))
    f=np.hypot(x,y)
    mid=(f>=.08)&(f<=.22)
    stripe=(abs(x)>=.30)&(abs(x)<=.45)&(abs(y)>=.03)&(abs(y)<=.15)
    return np.array([spectrum[stripe].sum()/spectrum[mid].sum(),np.sqrt(spectrum[mid].sum())/lum.mean()])


def protected(chart,row):
    uv=full(chart.sample(row)[...,:2])
    z=chart.body.raster
    outside=full(((z.ids>0)&(z.ids<=z.ends[0])).astype('f'))<.65
    u,v=uv.transpose(2,0,1)
    for x,y,r,h,t in chart.rig['eyes']:
        a=(u-x)*np.cos(t)+(v-y)*np.sin(t)
        b=(v-y)*np.cos(t)-(u-x)*np.sin(t)
        outside|=(abs(a)<=1.30*r)&(abs(b)<=3*h)
    x,y,r,t=chart.rig['mouth']
    a=(u-x)*np.cos(t)+(v-y)*np.sin(t)
    b=(v-y)*np.cos(t)-(u-x)*np.sin(t)
    return outside|(np.hypot(a,2*b)<1.11*r)


def compare(exe,a,orig,specs,rows,baseline,job,pause):
    before,after=[receipt(base/'turn') for base in (baseline,job)]
    left,right=[doc['identity']['continuity'] for doc in (before,after)]
    assert 'profile' not in left and right['profile']==100
    extra={file:digest(HERE/file) for file in ('flag.py','flag.nex')}
    assert right==dict(left,profile=100,programs={**left['programs'],**extra})
    assert right['nex']==digest(exe) and right['driver']==digest(ROOT/'ojos')
    assert before['lens']==after['lens'] and before['response_lens']==after['response_lens']
    assert before['audio']==after['audio']
    for keyname in ('music','accent','air','resonance'):
        name=keyname+'.wav'
        assert digest(a.media/name)==digest(baseline/'kit'/name)==digest(job/'kit'/name)
    movie=job/'kit/film.mp4'
    clock(movie,True)
    assert packets(movie)==packets(a.media/'film.mp4')
    assert audio(movie)==audio(baseline/'kit/film.mp4')
    if pause:
        checkpoint=json.loads(pause.read_bytes())
        assert checkpoint['identity']==after['identity']
        assert checkpoint['frames']==after['frames'][:147]
        assert [(r['first'],r['count']) for r in after['runs']]==[(0,147),(147,133)]
    assert all(r['unet']==0 for r in after['runs'])
    charts=[]
    counts=[0,0]
    rgb=[]
    changed=checked=0
    try:
        for role,p in enumerate((a.performer,a.partner)):
            assert p['role']==role
            charts.append(Geometry(exe,a.cache,orig,specs,role,p['subject']))
        for k,row in enumerate(rows):
            role=int(row[0])
            x=raw(baseline/'turn',before,k)
            y=raw(job/'turn',after,k)
            rgb.append(key(y))
            diff=(x!=y).any(-1)
            frame=after['frames'][k]
            n=int(diff.sum())
            assert frame==dict(before['frames'][k],sha256=frame['sha256'],profile_pixels=n)
            if n:
                assert abs(row[1])>6
                zone=protected(charts[role],row)
                assert not (diff&zone).any(),k
                changed+=n
                checked+=int(zone.sum())
                counts[role]+=1
            if k==142:
                power,detail=band(y)/band(x)
                assert power<=.70 and detail>=.85,(power,detail)
        assert min(counts)>30 and checked>changed
        return dict(frames=counts,pixels=changed,protected=checked,relative_power=round(float(power),6),
                    detail=round(float(detail),6),rgb=rgb)
    finally:
        for chart in charts:
            chart.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--jobs',type=Path,nargs=2)
    p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    scene=HERE/'iria/set'
    exe=args.nex.resolve()
    a=SimpleNamespace(nex=exe,source=scene/'turn',control=scene/'scene/control',cache=scene.parent/'cast',
                      video=True,actor='iria',respuesta={},media=scene/'kit')
    _,orig,specs,rows,_=inspect_take(a)
    check(exe,rows)
    result={'engines':2,'levels':3}
    if args.jobs:
        result.update(compare(exe,a,orig,specs,rows,*args.jobs,args.checkpoint))
    print(json.dumps(result,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
