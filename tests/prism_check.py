"""Checks for the hosted Prism CLI, NEX prior, eye calibration and preserved films."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/prism'))
from studio import sources,takes,beacon,content,digest,m
from prism_surface import cornea,combine,register,pigment
from material import material
from fidelity import aperture,fuse,facial_support


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('expected rejection')


def contract(nex):
    rig=dict(eyes=[[154,165,27,9,0],[287,167,26,9,.02]],mouth=[224,310,54,0])
    landmarks=([155,164,290,169],[157,165,8],[289,165,9],[224,310,10])
    assert np.max(register(rig,landmarks)['displacement'])<.03
    reject(register,rig,[[154,186,277,185],*landmarks[1:]])
    reject(register,rig,[*landmarks[:3],[224,340,2]])
    reject(register,rig,[landmarks[0],[155,165,0],*landmarks[2:]])
    palette=pigment('grey green eyes',None,None,None)
    assert palette['color'][1]>max(palette['color'][::2])
    rng=np.random.default_rng(1982)
    z=rng.normal(size=(64,64,4)).astype('f')
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        z.astype('<f4').tofile(folder/'subject.f32')
        q,mask=material(nex,folder,rig)
        qb,mb=material(nex,folder,rig,'interpret')
        assert np.array_equal(q,qb) and np.array_equal(mask,mb)
        padded=np.pad(z.astype(float),((3,3),(3,3),(0,0)),mode='edge')
        y,x=np.mgrid[-3:4,-3:4]
        g=np.exp(-(x*x+y*y)/(2*.74**2))
        avg=sum(w*padded[j:j+64,i:i+64] for (j,i),w in np.ndenumerate(g/g.sum()))
        err=float(np.max(abs(q-(.43*avg+.51*z))))
        assert err<2e-7 and mask[20,19,0]==1 and mask[0,0,0]==0
    field=np.zeros((64,96,4),'f')
    matte=np.zeros((64,96,1),'f')
    matte[8:44,18:62]=1
    field[:,6:70]=z
    fields=(field,matte,field,None)
    shut=q.copy()
    shut[20,19]+=1
    (opened,_,closed,_),proof=combine(dict(offset=6),fields,q,mask,z,shut)
    assert np.array_equal(opened[matte[...,0]==0],field[matte[...,0]==0])
    assert proof['locked']>3000 and np.count_nonzero((opened!=closed).any(axis=2))==1
    shut[0,0]=77
    reject(combine,dict(offset=6),fields,q,mask,z,shut)
    _,rows,_=beacon.compile_take(nex,beacon.plan(nex,'Ines Nai muelle cuerdas+pulso'))
    c=cornea(nex,rows)
    assert np.array_equal(c,cornea(nex,rows,'interpret'))
    # Half-vector law by reflecting the camera axis in the predicted normal.
    nx,ny=(c[:,:2]/1.43).T
    nz=np.sqrt(1-nx*nx-ny*ny)
    reflected=np.stack((2*nx*nz,2*ny*nz,2*nz*nz-1),axis=1)
    light=np.stack((.39*rows[:,16]-.12*np.sin(np.radians(rows[:,1])),
                    .21*rows[:,17]-.23,np.ones(len(rows))),axis=1)
    light/=np.linalg.norm(light,axis=1)[:,None]
    assert np.max(abs(reflected-light))<1e-12
    assert np.all(c[:,2:]>0) and np.ptp(c[:,0])>.42
    y,x=np.indices((198,352),dtype='f')*2+1
    stop=aperture(np.stack([x,y],axis=-1),rig)
    support=facial_support(np.stack([x,y],axis=-1),rig)
    assert support.shape==stop.shape and np.all((0<=support)&(support<=1))
    assert not support[297:324,178:269].any() and not support[:,:45].any()
    assert support[165,154]==1 and support[167,287]==1
    a=rng.integers(0,256,size=(396,704,3),dtype=np.uint8)
    b=255-a
    assert np.array_equal(a,fuse(a,a,stop))
    assert np.array_equal(fuse(a,b,stop)[stop==1],b[stop==1])
    assert stop[165,154]==1 and stop[167,287]==1 and stop[310,224]==0
    with tempfile.TemporaryDirectory() as folder:
        def cli(*args,ok=False):
            p=subprocess.run([ROOT/'prism',*args,'--nex',nex],capture_output=True,cwd=folder,
                             env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
            assert (p.returncode==0)==ok and not b'Traceback' in p.stderr,p.stderr
            if ok:
                return json.loads(p.stdout)
        line='Nai Eli tren'
        assert cli(line,ok=True)['max_unet']==292
        assert cli(line,'--fix','nai',ok=True)['max_unet']==322
        cli(line,'--fix','luz')
        cli('Nai Eli tren + teletransportar')
        cli(line,'photo','f','--fix','nai','--cpu','321')
        cli(line,'film','f')
        cli(line,'photo','f','--metal','-1')
        cli(line,'audio','f','--fix','nai')
        cli(line,'photo','reparto','--cpu','0')
        cli(line,'film','f','--cpu','0','--resume','--fix','nai')
        cli(line,'photo','f','--cpu','0','--cache','x','--weights','x')
        assert not list(Path(folder).iterdir())
    print('PASS prior and masks, drift refusals, 280 reflected rays, identity operations and CLI guards',err)


def cold(nex,root,actor,cache):
    # A hosted run must pay the full neural cost in the first photo pass.
    # A valid cached movie does not qualify.
    from assets import paths
    from material import key
    from prism_surface import path_for
    import prism_lids
    from types import SimpleNamespace
    from studio import orbit
    photo=m.manifest(root/f'picks-{actor}'/'result.json')
    ident=photo['identity']
    assert ident['backend']=='cpu' and ident['nex']==digest(nex)
    specs,_,_=beacon.compile_take(nex,ident['take'])
    run,=photo['runs']
    assert run['correction']==30 and run['count']==4 and run['first']==0
    total=0
    for i,(spec,req) in enumerate(specs):
        base=m.manifest(paths(cache,spec)[0]/'plate.json')
        side=m.manifest(orbit.keypath(cache,spec,req)/'side.json')
        assert side['identity']['backend']==base['backend']=='cpu'
        assert side['identity']['nex']==base['nex']==digest(nex)
        assert side['identity']['plate']==digest(paths(cache,spec)[0]/'plate.json')
        assert ident['inputs'][i]==content(side)
        assert base['stages'] and all(not r['cached'] and r['unet']>0 for r in base['stages'])
        count=sum(r['unet'] for r in base['stages'])+spec['job']['steps']
        assert count==side['plate_steps']==base['unet']
        assert side['unet']==count+req['job']['steps']-req['start']
        total+=side['unet']
        if spec['role']['name']==actor:
            args=SimpleNamespace(nex=nex,backend='cpu')
            source=key(args,spec['role'],base['info'])
            finish=path_for(cache,source)
            witness=ident['prism']['correction']
            assert digest(finish/'surface.json')==witness['material']
            lid_spec=prism_lids.recipe(args,base['info'],witness['material'])
            shut=prism_lids.paths(cache,lid_spec)
            assert digest(shut/'closed.json')==witness['eyelid']
            for folder,name,expected,n in [(finish,'surface',source,12),(shut,'closed',lid_spec,18)]:
                record=m.manifest(folder/(name+'.json'))
                assert record['unet']==n and record['identity']==expected
                assert digest(folder/(name+'.png'))==record['png']
                assert digest(folder/(name+'.f32'))==record['sha256']
    assert run['unet']==total+30 and 0<total<=beacon.budget(None,specs)
    print('PASS cold CPU',total,'actor and set steps + 30 material steps')


def verify(nex,root,actor):
    folder=root/('final-'+actor)
    doc=m.manifest(folder/'result.json')
    brief=doc['identity']
    request=brief['take']
    picks=m.manifest(root/f'picks-{actor}'/'result.json')
    pause=m.manifest(root/f'paused-{actor}.json')
    assert brief['nex']==digest(nex) and brief['sources']==beacon.sources()
    assert brief['prism']['actor']==actor and brief['prism']['sources']==sources()
    assert pause['identity']==brief and pause['frames']==doc['frames'][:43]
    assert pause['runs']==doc['runs'][:1]
    assert [(r['first'],r['count'],r['unet']) for r in doc['runs']]==[(0,43,0),(43,237,0)]
    assert brief['ticks']==list(range(280)) and len(doc['frames'])==280
    _,rows,cue=beacon.compile_take(nex,request)
    assert brief['rows']==content(rows.tolist()) and brief['audio']==content(cue)
    ticks=takes.select(nex,rows,brief['prism']['theme'])
    assert picks['identity']==dict(brief,ticks=ticks)
    assert [doc['frames'][k] for k in ticks]==picks['frames']
    for k,f in enumerate(doc['frames']):
        name=f'frame_{k:03d}.png'
        assert f['tick']==k and f['role']==rows[k,0] and f['sha256']==digest(folder/name)
        if f['role']==brief['take']['job']['pair'].index(actor):
            assert 0<f['changed_px']<=704*396-f['protected_px']<704*396
        if k in ticks:
            assert f['sha256']==digest(root/f'picks-{actor}'/name)
    for name,sha in doc['exports'].items():
        assert digest(folder/name)==sha
    for name,sha in doc['audio']['stems'].items():
        assert digest(folder/(name+'.wav'))==sha
    assert len(doc['audio']['stems'])==4 and set(doc['exports'])=={'film.mp4','film.avi'}
    print('PASS',actor,'43 + 237, 4 picks, stems, media, row and source hashes')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--film',type=Path)
    p.add_argument('--cold',type=Path,help='require CPU sampling from an empty cache')
    p.add_argument('--actor',choices=['ines','luz','nai'])
    a=p.parse_args()
    if a.film:
        verify(a.nex.resolve(),a.film,a.actor)
        if a.cold:
            cold(a.nex.resolve(),a.film,a.actor,a.cold)
    else:
        assert not a.cold and not a.actor
        contract(a.nex.resolve())
