"""Numerical checks and a paired audit of the optional NEX material pass."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from lumen_eyes import Geometry, Image, HERE, audio, control, digest, m
from chart import full
from ocular import packets
from surface_detail import band, deposit, footprint, poses


def fixture(nex):
    rng=np.random.default_rng(274)
    y,x=np.indices((14,17),dtype='f')
    for transform in ([[1,0],[0,1]],[[1,5],[0,1]],[[2,.5],[0,-.5]],[[1,2],[2,4]]):
        a=np.asarray(transform)
        small=np.stack((x,y),-1)@a.T
        det,major,minor=footprint(*small.transpose(2,0,1))
        assert np.allclose(det,np.linalg.det(a),rtol=0,atol=1e-12)
        assert np.allclose([major,minor],np.linalg.svd(a,compute_uv=False)[:,None,None],rtol=0,atol=1e-12)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        src=tmp/'result.json'
        shutil.copyfile(HERE/'study/nai/control.json',src)
        _,_,rows,_=control(nex,tmp)
        keys=poses(nex,tmp,rows,0)
        assert keys==poses(nex,tmp,rows,0,'interpret')
        first=next(i for i,r in enumerate(rows) if r[0]!=0)
        assert all(t<first and rows[t,11]<=.04 for t in keys)
        # A short first shot must not borrow a view after the cut.
        bad=rows.copy()
        bad[12,0]=1
        try:
            poses(nex,tmp,bad,0)
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError('borrowed an angle from another shot')
        signal=rng.normal(size=x.shape).astype('f')
        coverage=rng.random(x.shape,dtype='f')
        coords=np.stack((x+.75,y+.625,coverage),-1)
        # Independent bilinear accumulation, including first and second moments.
        ref=np.zeros((512,512,3))
        for i,j in np.ndindex(signal.shape):
            value=float(signal[i,j])
            for z,a in enumerate((.875,.125)):
                for t,b in enumerate((.75,.25)):
                    ref[i+z,j+t]+=np.array([value,value**2,1])*float(coverage[i,j])*a*b
        out=deposit(nex,tmp,signal,coords)
        assert np.array_equal(out,deposit(nex,tmp,signal,coords,'interpret'))
        assert np.allclose(out,ref,rtol=2e-7,atol=1e-7)
        # A coverage boundary in constant light must not become a crease.
        support=rng.uniform(.5,2,size=(96,96)).astype('f')
        support[:30,:32]=0
        def response(log):
            return band(np.stack([support*log,support*log**2,support],-1))
        flat=response(4.)
        assert not flat[:30,:32].any() and flat[...,2].max()==1
        assert np.max(abs(flat[...,0]))<1.e-5
        # A constant offset in log light leaves registered detail intact.
        pattern=rng.normal(4.,.025,size=support.shape).astype('f')
        actual=response(pattern)
        assert np.max(abs(actual[...,0]))>.025
        assert np.allclose(actual,response(pattern+.8),rtol=0,atol=1.e-5)
        assert np.array_equal(band(np.zeros_like(flat)),np.zeros_like(flat))
        print('PASS four Jacobians, first-shot isolation, 238 deposits, two engines',keys)
        print('PASS flat field, exposure shift and missing samples')


def mask(field,rig):
    # Test the protected zones independently of the renderer's smooth masks.
    x,y=field[...,0],field[...,1]
    protected=field[...,5]<=.14
    for a,b,w,h,t in rig['eyes']:
        dx,dy=x-a,y-b
        protected|=(abs(np.cos(t)*dx+np.sin(t)*dy)<=1.25*w)&(abs(np.cos(t)*dy-np.sin(t)*dx)<=2.89*h)
    mx,my,w,t=rig['mouth']
    dx,dy=x-mx,y-my
    protected|=np.hypot((np.cos(t)*dx+np.sin(t)*dy)/w,(np.cos(t)*dy-np.sin(t)*dx)/(.45*w))<=1
    return protected


def audit(nex,ctl,cache,baseline,job,checkpoint):
    prev,turn=baseline/'turn',job/'turn'
    old,new=[m.manifest(p/'result.json') for p in (prev,turn)]
    ident=new['identity']
    a,b=[d['identity']['continuity'] for d in (old,new)]
    assert b['skin'] and not b['lids_only'] and not a.get('skin') and not a['lids_only']
    assert ident==dict(old['identity'],continuity=b)
    assert b['nex']==digest(nex) and b['control']==digest(ctl/'result.json')
    for key in ('parent','input','frames','control','master','version'):
        assert a[key]==b[key]
    for name in ('surface_detail.py','baseline.nex','deposit.nex','band.nex','surface.nex','ocular.py','eyelid.py'):
        assert b['programs'][name]==digest(HERE/name)
    cp=m.manifest(checkpoint)
    assert cp['material']==new['material'] and cp['identity']==ident
    assert cp['frames']==new['frames'][:67] and cp['runs']==new['runs'][:1]
    assert [(r['first'],r['count'],r['unet']) for r in new['runs']]==[(0,67,0),(67,213,0)]
    assert len(old['frames'])==len(new['frames'])==280
    assert old['audio']['stems']==new['audio']['stems']
    for folder,record in ((prev,old),(turn,new)):
        for stem,sha in record['audio']['stems'].items():
            assert digest(folder/(stem+'.wav'))==sha
        assert digest(folder/'film.mp4')==record['exports']['film.mp4']
    assert audio(prev/'film.mp4')==audio(turn/'film.mp4')
    assert packets(prev/'film.mp4')==packets(turn/'film.mp4')
    control_doc,specs,rows,_=control(nex,ctl)
    role=ident['take']['job']['pair'].index(ident['lumen']['actor'])
    chart=Geometry(nex,cache,control_doc['identity'],specs,role,ident['lumen']['subject'])
    with tempfile.TemporaryDirectory() as folder:
        assert new['material']['views']==poses(nex,Path(folder),rows,role)
    edited=total=protected=other=0
    try:
        for k,(frame,base) in enumerate(zip(new['frames'],old['frames'])):
            name=f'frame_{k:03d}.png'
            assert frame['tick']==base['tick']==k and frame['eyes']==base['eyes']
            assert digest(prev/name)==base['sha256'] and digest(turn/name)==frame['sha256']
            changed=frame['skin_pixels']
            assert (changed==0)==(base['sha256']==frame['sha256'])
            if rows[k,0]!=role or abs(rows[k,1])<=5:
                assert changed==0
                other+=int(rows[k,0]!=role)
            if not changed:
                continue
            with Image.open(prev/name) as x, Image.open(turn/name) as y:
                delta=np.abs(np.asarray(x,dtype=int)-np.asarray(y,dtype=int))
            diff=delta.max(axis=2)>0
            assert int(diff.sum())==changed and delta.max()<=22
            excluded=mask(full(chart.sample(rows[k])),chart.rig)
            assert not (diff&excluded).any()
            total+=changed
            protected+=int(excluded.sum())
            edited+=1
    finally:
        chart.close()
    assert edited and total>0 and other==133
    kit=job/'kit'
    manifest=m.manifest(kit/'manifest.json')
    assert manifest['receipt']==digest(turn/'result.json')
    assert len(manifest['photos'])==4 and len(manifest['sha256'])==9+int(b['master'])
    for name,sha in manifest['sha256'].items():
        assert Path(name).name==name and digest(kit/name)==sha
    for p in manifest['photos']:
        assert new['frames'][p['tick']]['sha256']==manifest['sha256'][p['file']]
    assert manifest['sha256']['film.mp4']==new['exports']['film.mp4']
    print(json.dumps(dict(changed=edited,other=other,protected=protected,pixels=total,
                          material=new['material']),separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',type=Path,nargs=5,metavar=('CONTROL','CACHE','EYES','SKIN','CHECKPOINT'))
    a=p.parse_args()
    if a.job:
        audit(a.nex.resolve(),*a.job)
    else:
        fixture(a.nex.resolve())
