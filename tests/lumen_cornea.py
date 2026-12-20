"""Independent ray, interface, gaze, aperture, time and edit checks."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from lumen_eyes import Geometry,Image,control,digest,m,HERE,reject
from chart import full
from cap import chief,trace,footprint,DEPTH,INDEX
from ocular import packets
from night import lamps


def project(xy,ctrl,depth,index):
    # Solve the sphere quadratic from a point in front. Project a unit
    # transmitted ray onto the base using tangential Snell continuity.
    axis,view=np.split(ctrl[:6],2)
    origin=np.column_stack([xy.astype(float),np.zeros(len(xy))])+4*view
    b=(origin+axis)@view
    disc=b*b-np.sum((origin+axis)**2,1)+1
    hit=origin-(b-np.sqrt(np.maximum(0,disc)))[:,None]*view
    normal=hit+axis
    on=(disc>0)&(hit@axis>=-depth)
    n=normal[on]
    dot=n@view
    tan=(dot[:,None]*n-view)/index
    ray=tan-n*np.sqrt(1-np.sum(tan*tan,1))[:,None]
    length=(-depth-hit[on]@axis)/(ray@axis)
    assert np.all(length>=0)
    end=hit[on]+length[:,None]*ray
    # Rodrigues' rotation about the cross product from +z to axis.
    y=np.cross([0.,0.,1.],axis)
    ang=np.arctan2(np.linalg.norm(y),axis[2])
    if ang:
        y/=np.linalg.norm(y)
    plane=np.eye(3)[:2]
    basis=(plane*np.cos(ang)+np.cross(y,plane)*np.sin(ang)
           +np.outer(plane@y,y)*(1-np.cos(ang)))
    expected=np.zeros((len(xy),6))
    expected[on]=np.column_stack([end@basis.T,n,dot])
    return expected


def emitters(exe,tmp,rows,rays,tilts,rng):
    # Evaluate the reflected angle using acos. The engine instead
    # measures chord length directly in three dimensions.
    stage=lamps(exe,tmp,rows)
    direct=soft=dark=0
    worst=0
    for k in (0,17,43,60,158,187,194):
        tracks=rays[k]
        xy=[rng.uniform(-.86,.86,size=(4096,2)).astype('f') for _ in tracks]
        spec=(stage[k],tilts)
        _,out=trace(exe,tmp,xy,tracks,stage=spec)
        _,alt=trace(exe,tmp,xy,tracks,'interpret',stage=spec)
        _,parts=trace(exe,tmp,xy,tracks,stage=spec,separate=True)
        _,check=trace(exe,tmp,xy,tracks,'interpret',stage=spec,separate=True)
        for i,ctrl in enumerate(tracks):
            assert np.array_equal(out[i],alt[i])
            assert np.array_equal(parts[i],check[i])
            d=project(xy[i],ctrl,DEPTH,INDEX)
            n=d[:,2:5]
            ray=n*(2*d[:,5:])-ctrl[3:6]
            ref=np.zeros_like(n)
            t=tilts[i]
            c,s=np.cos(t),np.sin(t)
            for component,l,tint,f in zip(parts[i],stage[k],([1,.81,.58],[.66,.83,1]),(1.58,1.48),strict=True):
                light=np.array([[c,s,0],[-s,c,0],[0,0,1]])@l[:3]
                dist=2*np.sin(.5*np.arccos(np.clip(ray@light,-1,1)))
                inner,outer=.72*l[4],2.35*l[4]+.025
                p=np.clip((outer-dist)/(outer-inner),0,1)
                p[(d[:,5]==0)|(n@light<=0)]=0
                direct+=int((p==1).sum())
                soft+=int(((p>0)&(p<1)).sum())
                contribution=(p**2*(3-2*p)*f*l[3])[:,None]*tint
                assert np.array_equal(component==0,contribution==0)
                worst=max(worst,float(np.abs(contribution-component).max()))
                ref+=contribution
            dark+=int((ref.sum(1)==0).sum())
            assert np.array_equal(out[i]==0,ref==0)
            worst=max(worst,float(np.abs(ref-out[i]).max()))
    assert min(direct,soft,dark)>0 and worst<8.e-8
    return dict(rays=7*2*4096,core=direct,partial=soft,dark=dark,max_error=worst)


def fixture(exe):
    # Orthographic and sheared charts, including a seam and a corner.
    y,x=np.mgrid[:7,:8].astype(float)
    i,j=np.array([2,4]),np.array([3,5])
    q,b=footprint((x+2*y)/20,(.5*x-y)/9,(i,j),20,9)
    for n,(dx,dy) in enumerate([(-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)]):
        np.testing.assert_allclose(q.reshape(4,2)[n]*20,j+dx+2*(i+dy),rtol=0,atol=1e-13)
        np.testing.assert_allclose(b.reshape(4,2)[n]*9,.5*(j+dx)-i-dy,rtol=0,atol=1e-13)
    x[2,4]=1000
    q,b=footprint(x,y,(np.array([2,0]),np.array([3,0])),1,1)
    assert np.all(q[::2]==3) and np.max(abs(q[1::2]))<=.25
    rng=np.random.default_rng(9140)
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        shutil.copyfile(HERE/'study/nai/control.json',tmp/'result.json')
        base,specs,rows,_=control(exe,tmp)
        cache=HERE/'fixture'
        from chart import Chart
        chart=Chart(exe,cache,base['identity'],specs,0)
        try:
            rays=chief(exe,tmp,chart.rig,rows)
            assert np.array_equal(rays,chief(exe,tmp,chart.rig,rows,'interpret'))
            assert np.array_equal(rays[:,:,:3].reshape(-1,6),rows[:,44:50])
        finally:
            chart.close()
        # A moving camera must not move the apparent centre. Exercise
        # both eyes independently even at the opposite sign of head yaw.
        source=[]
        for k,row in enumerate(rows):
            for i,eye in enumerate(chart.rig['eyes']):
                yaw,pitch=np.deg2rad(row[[1,34]])
                c,s=np.cos(eye[4]),np.sin(eye[4])
                basis=np.array([[c,s,0],[-s,c,0],[0,0,1]])
                v=basis@[-np.sin(yaw)*np.cos(pitch),-np.sin(pitch),np.cos(yaw)*np.cos(pitch)]
                ctrl=rays[k,i]
                assert np.allclose(ctrl[3:6],v,atol=1e-13,rtol=0)
                q=project(ctrl[None,6:],ctrl,DEPTH,INDEX)[0]
                assert q[5]>0
                source.append(np.linalg.norm(q[:2]))
        assert max(source)<1.e-8
        worst=valid=count=0
        for k in (0,42,61,82,104,146,158,192,210,279):
            tracks=rays[k]
            xy=[np.vstack([ctrl[6:],rng.uniform(-1.3,1.3,size=(511,2))]).astype('f') for ctrl in tracks]
            for depth,index in ((DEPTH,INDEX),(.24,1.),(.51,1.68)):
                actual=trace(exe,tmp,xy,tracks,depth=depth,index=index)
                other=trace(exe,tmp,xy,tracks,'interpret',depth,index)
                for i,d in enumerate(actual):
                    assert np.array_equal(d,other[i])
                    exp=project(xy[i],tracks[i],depth,index)
                    assert np.array_equal(d[:,5]>0,exp[:,5]>0)
                    worst=max(worst,float(np.max(abs(d-exp))))
                    valid+=int((d[:,5]>0).sum())
                    count+=len(d)
        assert worst<8.e-8 and 0<valid<count
        reject(trace,exe,tmp,xy,tracks,'run',.35,.88)
        reject(trace,exe,tmp,xy,tracks,'interpret',0.,1.34)
        lamps_check=emitters(exe,tmp,rows,rays,[e[4] for e in chart.rig['eyes']],rng)
        print(json.dumps(dict(chief=len(source),chief_max=max(source),rays=count,
                              hits=valid,max_error=worst,emitters=lamps_check),separators=(',',':')))


def audit(exe,ctrl,cache,old,new,cp):
    parent,child=[m.manifest(p/'result.json') for p in (old,new)]
    a,b=[o['identity']['continuity'] for o in (parent,child)]
    assert b['cornea'] and not b['skin'] and not b['lids_only']
    assert child['lens']['samples_per_pixel']==4
    assert child['lens']['emitters']==2
    if b.get('wet'):
        assert child['lens']['film']=='nex-tear/2'
        assert b['programs']['lighting.py']==digest(HERE.parent/'beacon/lighting.py')
        for name in ('tear.py','tear.nex'):
            assert b['programs'][name]==digest(HERE/name)
    else:
        assert 'film' not in child['lens']
    assert not any(a.get(k) for k in ('cornea','skin','lids_only'))
    assert all(a[k]==b[k] for k in ('input','parent','control','frames','version'))
    assert child['identity']==dict(parent['identity'],continuity=b)
    assert b['nex']==digest(exe) and b['control']==digest(ctrl/'result.json')
    for name in ('cap.py','chief.nex','dome.nex','chart.py','scatter.nex','night.py','ocular.py'):
        assert b['programs'][name]==digest(HERE/name)
    assert len(parent['frames'])==len(child['frames'])==280
    assert child['audio']==parent['audio']
    for folder,d in ((old,parent),(new,child)):
        assert d['exports']['film.mp4']==digest(folder/'film.mp4')
    assert packets(old/'film.mp4')==packets(new/'film.mp4')
    if cp:
        stamp=m.manifest(cp)
        assert stamp['lens']==child['lens'] and stamp['identity']==child['identity']
        assert stamp['frames']==child['frames'][:43] and stamp['runs']==child['runs'][:1]
        assert [(s['first'],s['count'],s['unet']) for s in child['runs']]==[(0,43,0),(43,237,0)]
    base,specs,rows,_=control(exe,ctrl)
    assert child['identity']['lumen']['actor']==child['identity']['take']['job']['pair'][0]
    keys=child['lens']['views']
    assert len(set(keys))==len(keys)==3 and all(0<=k<82 and rows[k,0]==0 and
            rows[k,11]<=.04 and abs(rows[k,1])<5 for k in keys)
    chart=Geometry(exe,cache,base['identity'],specs,0,child['identity']['lumen']['subject'])
    kept=edited=pixels=0
    try:
        for k,(f,g) in enumerate(zip(parent['frames'],child['frames'])):
            filename=f'frame_{k:03d}.png'
            assert f['tick']==g['tick']==k and f['role']==g['role']==rows[k,0]
            assert digest(old/filename)==f['sha256'] and digest(new/filename)==g['sha256']
            if rows[k,0]!=0 or rows[k,11]>.04:
                assert f==g
                kept+=1
                continue
            with Image.open(old/filename) as left,Image.open(new/filename) as right:
                changed=np.any(np.asarray(left)!=np.asarray(right),2)
            uv=full(chart.sample(rows[k])[...,:2])
            allowed=np.zeros_like(changed)
            for x,y,r,h,t in chart.rig['eyes']:
                a,b=(uv-[x,y]).reshape(-1,2).T
                u=np.cos(t)*a+np.sin(t)*b
                v=np.cos(t)*b-np.sin(t)*a
                allowed|=((abs(u)<=1.26*r)&(abs(v)<=2.2*h)).reshape(changed.shape)
            assert not np.any(changed&~allowed) and changed.any()
            edited+=1
            pixels+=int(changed.sum())
    finally:
        chart.close()
    assert (kept,edited)==(148,132)
    print(json.dumps(dict(kept=kept,edited=edited,pixels=pixels,material=child['lens']),
                     separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',type=Path,nargs=4,metavar=('CONTROL','CACHE','BEFORE','AFTER'))
    p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    if args.job:
        audit(args.nex.resolve(),*args.job,args.checkpoint)
    else:
        fixture(args.nex.resolve())
