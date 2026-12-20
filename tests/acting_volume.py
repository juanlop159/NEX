"""Audit the motion kernel, a control film and a head-driven performance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from acting_movie import read,sha,frames,picture,stream,wav,decode
from performance import identity,matte,rigged_head,fingerprint,compile_take
from transport import PROGRAM,response,Volume


def oracle(degrees):
    # Linear state-space check with six semi-implicit Euler steps per interval.
    # Compose the affine step once and advance by matrix powers.
    stiffness=np.array([[-332.,72.,0.],[170.,-214.,44.],[0.,114.,-114.]])
    damping=np.diag([18.,14.,10.])
    gain=np.array([-.36,-.47,-.58])
    A=np.eye(7)
    A[3:6,:3]=stiffness/120
    A[3:6,3:6]-=damping/120
    A[3:6,6]=gain/120
    A[:3]+=A[3:6]/120
    step=np.linalg.matrix_power(A,6)
    state=np.zeros(7)
    sine=np.sin(np.radians(degrees))
    speed=np.diff(sine,prepend=sine[0])*20
    result=[]
    for i,acc in enumerate(np.diff(speed,prepend=0.)*20):
        state[6]=acc
        state=step@state
        u=min(1.,(len(degrees)-1-i)/6)
        result.append(u*u*(3-2*u)*state[:3]/np.hypot(1,state[:3]/.064))
    return np.array(result)


def kernel(nex):
    inputs=[np.zeros(161),np.linspace(-20,20,281),np.array([0.,1.,2.,1.,0.,0.,0.,0.]),
            20*np.sin(np.linspace(0,8*np.pi,281)),np.tile([20.,-20.],80)]
    worst=0
    for turns in inputs:
        reference=oracle(turns)
        vm=response(nex,turns)
        interpreter=response(nex,turns,'interpret')
        np.testing.assert_array_equal(vm,interpreter)
        worst=max(worst,float(abs(vm-reference).max()))
        np.testing.assert_allclose(vm,reference,atol=1e-12,rtol=0)
    assert not response(nex,inputs[0]).any()
    # Versions with identical instantaneous poses can have different stored motion.
    x=np.zeros(161)
    x[10:24]=np.linspace(0,12,14)
    assert np.linalg.norm(response(nex,x)[24])>1.e-4
    bad=[[],[1,2],[0,20.01,0],[-21,0,0],[0]*962]
    with tempfile.TemporaryDirectory() as td:
        for seq in bad:
            (Path(td)/'turns.json').write_text(json.dumps(seq))
            for mode in ('run','interpret'):
                p=subprocess.run([nex,mode,PROGRAM],cwd=td,capture_output=True,timeout=30)
                assert p.returncode and not p.stdout
    return dict(samples=sum(map(len,inputs)),max_abs=worst,refused=len(bad)*2)


def metrics(head,model,rig,signals,motion):
    a,b=rig['eyes']
    x0=(a[0]+b[0])/2
    y0=(a[1]+b[1])/2
    d=b[0]-a[0]
    x,y=head.x,head.y
    u=(x-x0)/d
    v=(y-y0)/d
    lip=rig['mouth'][1]
    lateral=(abs(u[:,:-1])>.8)&(abs(u[:,:-1])<1.52)&(v[:,:-1]>-1.1)&(v[:,:-1]<1.)
    features=(abs(u)<.75)&(v>-.38)&(v<1.25)
    shoulder=y>lip+1.14*d
    records=[]
    # A reduced pivot radius looked more frontal despite a nominally equal
    # yaw. Require the original displacement on the central face.
    centre=features&(y<lip+.50*d)
    outside=(abs(u)>=1.78)&(y<lip)
    drift=0.

    for s,lag in zip(signals,motion,strict=True):
        angle=np.radians(s[4])
        before=(float(np.cos(angle))-1)*(x-head.pivot)*head.weight+float(np.sin(angle))*head.depth
        after=model.delta(s[4],lag)
        bend=after-model.delta(s[4],np.zeros(3))
        assert not bend[features].any()
        drift=max(drift,float(np.max(abs(after[centre]-before[centre]))))
        assert drift<1e-5
        assert np.allclose(after[outside],before[outside],rtol=0,atol=1e-5)
        assert not after[shoulder].any()
        fields=[]
        for flow in [before,after]:
            slope=np.diff(x+flow,axis=1)*.5
            assert slope.min()>.12 and np.isfinite(slope).all()
            fields.append([slope.min(),slope.max(),abs(slope[lateral]-1).max(),
                           np.square(slope[lateral]-1).mean(),abs(flow).max()])
        records.append(fields)
    t=np.array(records)
    out=dict(central_drift_px=drift)
    for i,name in enumerate(('control','volume')):
        c=t[:,i,:]
        out[name]=dict(min_scale=float(c[:,0].min()),max_scale=float(c[:,1].max()),
                       worst_lateral=float(c[:,2].max()),rms_lateral=float(np.sqrt(c[:,3].mean())),
                       max_shift=float(c[:,4].max()))
    return out


def movie(nex,source,base,film):
    doc=read(film/'result.json')
    prior=read(base/'result.json')
    assert doc['programs']==fingerprint(nex)
    assert doc['volume'] and not prior.get('volume')
    assert doc['source']==prior['source']==sha(source/'result.json')
    for key in ('stages','parent','timing','plan','cue','side','rain','eyelid','reflections','alignment','iris'):
        assert doc[key]==prior[key],key
    n=doc['plan']['frames']
    for folder,item in [(base,prior),(film,doc)]:
        frames(folder,item,n)
        wav(folder,item,n,doc['plan']['accent'])
    assert doc['audio']['stems']==prior['audio']['stems']
    assert stream(film/'film.mp4','0:a','adts')==stream(base/'film.mp4','0:a','adts')
    old,_,_,_,scene,target=identity(SimpleNamespace(nex=nex,source=source))
    plan,spec,controls,signals,cue=compile_take(nex,doc['plan']['line'],old['side'],old['seed'],old['rain'])
    assert plan==doc['plan'] and spec==doc['timing'] and cue==read(film/'cue.json')
    rig=target[2]
    head,protect=rigged_head(rig,matte(nex,scene))
    model=Volume(head,protect,source/'assets/actor/subject.png')
    motion=np.asarray(doc['volume']['motion'])
    np.testing.assert_allclose(motion,oracle(signals[:,4])[:-1],atol=1e-12,rtol=0)
    truth=model.audit(signals[:-1,4],motion)
    grids={}
    for k,(s,lag) in enumerate(zip(signals[:-1],motion,strict=True)):
        uv,_,step=model.project(s[4],lag)
        assert step==doc['frames'][k]['step']
        grids[str(k)]=hashlib.sha256(uv.tobytes()).hexdigest()
    assert dict(truth,maps=grids)==doc['volume']
    summary=metrics(head,model,rig,signals[:-1],motion)
    assert summary['volume']['min_scale']==doc['minimum_step']
    for key in ('worst_lateral','rms_lateral'):
        assert summary['volume'][key]<summary['control'][key]
    assert doc['volume']['peak_bend_px']>0
    identical=0
    for i,(a,b) in enumerate(zip(prior['frames'],doc['frames'],strict=True)):
        assert a['controls']==b['controls']==controls[i].tolist()
        assert a['signal']==b['signal']==signals[i].tolist()
        if a['sha256']==b['sha256']:
            identical+=1
        if not a['signal'][4] and not motion[i].any():
            assert a['sha256']==b['sha256']
        if i in plan['beats']:
            assert round(signals[i,4],6)==plan['turns'][plan['beats'].index(i)]
            if abs(signals[i,4])>4:
                assert a['sha256']!=b['sha256']
            with Image.open(picture(film,i)) as png:
                assert png.size==(512,512)
    assert identical and identical<n
    return dict(**summary,frames=n,identical=identical,bend_px=doc['volume']['peak_bend_px'],
                parent=doc['parent'],film=sha(film/'film.mp4'),baseline=sha(base/'film.mp4'),
                guide_cells=doc['volume']['guide_cells'],stems=doc['audio']['stems'],
                decode=decode(film,n))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('nex',type=Path)
    ap.add_argument('--compare',nargs=3,type=Path,metavar=('NIGHT','CONTROL','FILM'))
    args=ap.parse_args()
    exe=args.nex.resolve()
    data=movie(exe,*(p.resolve() for p in args.compare)) if args.compare else kernel(exe)
    print(json.dumps(data,separators=(',',':'),allow_nan=False))
