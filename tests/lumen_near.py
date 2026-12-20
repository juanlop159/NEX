"""Check the binocular partial look and optionally its registered full-length render."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from lumen_eyes import HERE, Geometry, control, m, digest
from lumen_fixation import scene
from fixation import setup, options, parse
from chart import content
from cap import chief


def synthetic(exe):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    options(parser,parser.add_mutually_exclusive_group())
    a=parser.parse_args(['--mirada','cerca@1-15'])
    parse(parser,a)
    assert a.mirada==dict(start=1,stop=15,reflection=100,near=True)
    rows=scene()
    rig={'eyes':[[180,200,25,8,0],[300,200,22,9,0]]}
    # A smaller iris on either side must also limit the companion eye.
    trials=[]
    with tempfile.TemporaryDirectory() as t:
        args=(exe,Path(t),rows,rig,0)
        _,lights,_,ramp=setup(*args,{k:v for k,v in a.mirada.items() if k!='near'})
        yaw,pitch=np.deg2rad(rows[:,[1,34]]).T
        view=np.stack([-np.sin(yaw)*np.cos(pitch),-np.sin(pitch),np.cos(yaw)*np.cos(pitch)],1)
        target=rows[:,44:50].reshape(len(rows),2,3)
        for radii in ((12,12),(6,12),(12,6)):
            style={'eyes':[[0,0,r] for r in radii]}
            vectors=target-view[:,None]
            distance=np.linalg.norm(vectors,axis=-1)*1.14*np.array([25,22])/radii
            expected=ramp*.55/np.hypot(.55,distance.max(1))
            expected_axis=target-expected[:,None,None]*vectors
            expected_axis/=np.linalg.norm(expected_axis,axis=-1,keepdims=True)
            for mode in ('run','interpret'):
                gaze,lamps,_,weight=setup(*args,a.mirada,mode=mode,style=style)
                np.testing.assert_allclose(weight,expected,rtol=0,atol=1.e-14)
                np.testing.assert_allclose(gaze[:,44:50].reshape(target.shape),expected_axis,rtol=0,atol=1.e-14)
                np.testing.assert_allclose(lights,lamps,rtol=0,atol=1.e-13)
                assert (weight*distance.max(1)<.55).all()
            trials.append(weight)
        for other in trials[1:]:
            assert np.all(other<=trials[0]) and np.any(other<trials[0])
    return dict(ratios=len(trials),rows=len(rows),engines=2)


def run(exe,ctrl,cache,scene,near,full):
    src=[m.manifest(folder/'result.json') for folder in [scene,near,full]]
    base,d,f=src
    assert all(len(doc['frames'])==280 for doc in src)
    cfg=d['identity']['continuity']
    for file in ('fixation.nex','fixation.py','cap.py','ocular.py','tear.py'):
        assert cfg['programs'][file]==digest(HERE/file)
    assert base['identity']['continuity']['fixation']==dict(start=-1,stop=-1,reflection=100)
    assert f['identity']['continuity']['fixation']==dict(start=146,stop=166,reflection=100)
    cue=d['identity']['continuity']['fixation']
    assert cue==dict(start=146,stop=166,reflection=100,near=True)
    for doc,folder in zip(src,(scene,near,full)):
        assert digest(folder/'film.mp4')==doc['exports']['film.mp4']
        assert doc['identity']==dict(base['identity'],continuity=doc['identity']['continuity'])
        assert doc['identity']['lumen']==base['identity']['lumen']
        assert doc['audio']==base['audio']
        assert doc['identity']['continuity']['frames']==base['identity']['continuity']['frames']
        assert doc['identity']['continuity']['control']==digest(ctrl/'result.json')
    assert d['identity']['continuity']['nex']==digest(exe)
    delta=[]
    for k,(a,b,c) in enumerate(zip(*(t['frames'] for t in src),strict=True)):
        assert a['eyes']['input']==b['eyes']['input']==c['eyes']['input']
        for frame,folder in zip((a,b,c),(scene,near,full)):
            assert frame['tick']==k and frame['sha256']==digest(folder/f'frame_{k:03d}.png')
        if b['sha256']!=a['sha256']:
            assert b['sha256']!=c['sha256']
            delta.append(k)
    assert delta==list(range(147,166))
    job,specs,rows,_=control(exe,ctrl)
    actor=d['identity']['lumen']
    chart=Geometry(exe,cache,job['identity'],specs,0,actor['subject'])
    try:
        with tempfile.TemporaryDirectory() as t:
            temp=Path(t)
            inputs=(exe,temp,rows,chart.rig,chart.role)
            lean,lights,axes,w=setup(*inputs,cue,style=chart.style)
            test=setup(*inputs,cue,mode='interpret',style=chart.style)
            normal,default,angles,gain=setup(*inputs,f['identity']['continuity']['fixation'])
            for a,b in zip(test,(lean,lights,axes,w)):
                np.testing.assert_allclose(a,b,rtol=0,atol=1.e-13)
            assert np.array_equal(default,lights) and angles==axes
            assert d['lens']['fixation']['lights']==base['lens']['fixation']['lights']==f['lens']['fixation']['lights']
            assert d['lens']['fixation']['envelope']==content(w.tolist())
            assert d['lens']['fixation']['axes']==content(chief(exe,temp,chart.rig,lean,angles=axes).tolist())
            assert ((0<=w)&(w<=gain)).all() and np.flatnonzero(w).tolist()==delta
            mask=(gain==1)
            assert mask.sum()==13
            both=[]
            for j,(eye,info) in enumerate(zip(chart.rig['eyes'],chart.style['eyes'])):
                cols=slice(44+3*j,47+3*j)
                radius=1.14*eye[2]/info[2]
                distances=[]
                for target in [lean,normal]:
                    np.testing.assert_allclose(np.linalg.norm(target[:,cols],axis=1),1.,rtol=0,atol=1.e-13)
                    travel=np.linalg.norm(target[mask,cols][:,:2]-rows[mask,cols][:,:2],axis=1)*radius
                    distances.append(dict(mean=float(travel.mean()),maximum=float(travel.max())))
                assert distances[0]['maximum']<distances[1]['maximum']
                both.append(distances)
            return dict(actor=actor['actor'],changed=delta,identical=280-len(delta),
                 weight=[float(w[mask].min()),float(w[mask].max())],travel_radii=both)
    finally:
        chart.close()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',nargs=5,type=Path,metavar=('CONTROL','CACHE','SCENE','NEAR','CAMERA'))
    a=p.parse_args()
    exe=a.nex.resolve()
    result=run(exe,*a.job) if a.job else synthetic(exe)
    print(json.dumps(result,separators=(',',':')))
