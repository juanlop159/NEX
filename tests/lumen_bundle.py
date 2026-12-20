"""Independent projection oracle, rejected optics, optional full RGB and PCM checks."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from lumen_eyes import HERE,audio,digest
from lumen_rgb import raw,receipt
from bundle import adjust,metric
from chart import control
from master import verify


def oracle(row):
    jac=np.asarray(row[:4]).reshape(2,2)
    v=np.asarray(row[4:])
    # Independent positive square root of the parallel-camera metric.
    eig,basis=np.linalg.eigh(np.eye(2)-np.outer(v[:2],v[:2]))
    plane=(basis*np.sqrt(eig))@basis.T
    u,s,_=np.linalg.svd(plane@jac)
    t=np.clip((1-v[2])/.12,0,1)
    gains=np.array([1.-(3*t*t-2*t**3)*min(1/3,1-s[1]/s[0]),1])
    return np.linalg.solve(plane,((u*gains)@u.T)@plane),plane


def check(exe,tmp):
    rng=np.random.default_rng(118)
    data=[]
    for z in [1.,.995,.94,.83,.62,.24]:
        for _ in range(16):
            phi=rng.uniform(0,2*np.pi)
            view=[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]
            jac=rng.uniform(-.19,.19,(2,2))+np.diag(rng.uniform(.4,2.,2))
            data.append([*jac.flatten(),*view])
    data.append([1,0,0,1,0,0,1])
    for mode in ('run','interpret'):
        for row,matrix in zip(data,metric(exe,tmp,data,mode),strict=True):
            ref,plane=oracle(row)
            np.testing.assert_allclose(matrix,ref,rtol=1e-11,atol=1e-11)
            if row[6]==1:
                assert np.array_equal(matrix,np.eye(2))
            ctrl=rng.uniform(-1,1,8)
            assert np.array_equal(adjust(ctrl[None,6:],ctrl,matrix),ctrl[None,6:])
            assert np.linalg.det(matrix)>=2/3-1e-11
        invalid=[[],[[1,0,0,1,0,0,2]],[[1,0,0,0,0,0,1]],
                 [[-1,0,0,1,0,0,1]],[[1,2]],[[1,0,0,1,0,1,0]]]
        for rows in invalid:
            try:
                metric(exe,tmp,rows,mode)
            except subprocess.CalledProcessError:
                pass
            else:
                raise AssertionError(rows)
    print(json.dumps(dict(engines=2,accepted=2*len(data),rejected=2*len(invalid))))


def recipe(doc,anillo,arc=None):
    programs={'iris':HERE.parents[1]/'iris'}
    for name in ('cap.py','bundle.py','bundle.nex'):
        programs[name]=HERE/name
    assert not (arc and anillo)
    if arc:
        assert arc in ('ambos','borde','sombra') and doc.get('arc')==arc
        assert doc.get('optics')=='nex-arc/1'
        for name in ('arc.nex','arc.py','eyelid.py','dome.nex','tear.py','tear.nex'):
            programs[name]=HERE/name
    else:
        assert 'arc' not in doc
    if anillo:
        assert doc.get('optics')=='nex-stroma/1'
        for name in ('stroma.nex','stroma.py','dome.nex','tear.py','tear.nex'):
            programs[name]=HERE/name
    elif not arc:
        assert 'optics' not in doc
    assert doc['programs']=={name:digest(path) for name,path in programs.items()}


def refused(doc,flag,arc=None):
    try:
        recipe(doc,flag,arc)
    except (AssertionError,KeyError):
        return
    raise AssertionError('accepted changed study')


def check_recipe():
    paths=['cap.py','bundle.py','bundle.nex','stroma.nex','stroma.py','dome.nex','tear.py','tear.nex']
    stamps={key:digest(HERE/key) for key in paths}
    stamps['iris']=digest(HERE.parents[1]/'iris')
    ring=dict(optics='nex-stroma/1',programs=stamps)
    basic=dict(programs={k:stamps[k] for k in ['iris',*paths[:3]]})
    source={**basic['programs']}
    for name in ('arc.nex','arc.py','eyelid.py','dome.nex','tear.py','tear.nex'):
        source[name]=digest(HERE/name)
    arc=dict(programs=source,optics='nex-arc/1',arc='ambos')
    recipe(arc,False,'ambos')
    refused(arc,False)
    refused(arc,True)
    refused(arc,False,'sombra')
    refused(basic,False,'ambos')
    refused(ring,False,'borde')
    for name in source:
        refused(dict(arc,programs={**source,name:'0'*64}),False,'ambos')
    recipe(basic,False)
    recipe(ring,True)
    refused(basic,True)
    refused(ring,False)
    refused(dict(programs=stamps),True)
    refused(dict(basic,optics='nex-stroma/1'),True)
    for name in stamps:
        refused(dict(ring,programs={**stamps,name:'0'*64}),True)


def film(exe,scene,show,out,stills,anillo=False,arc=None):
    show=show/'final'
    _,_,rows,_=control(exe,scene/'scene/control')
    previous,doc=map(receipt,[show,out])
    assert doc['version']=='nex-ray-study/1' and doc['unet']==0
    assert doc['control']==digest(scene/'scene/control/result.json')
    assert doc['night']==digest(scene/'turn/result.json')
    assert doc['performance']==digest(show/'result.json') and doc['nex']==digest(exe)
    assert doc['eyes']==previous['identity']['eyes']
    recipe(doc,anillo,arc)
    assert len(doc['frames'])==280
    if stills:
        sample=json.loads((stills/'result.json').read_bytes())
        recipe(sample,anillo,arc)
        assert all(sample[key]==doc[key] for key in
                   ('version','control','night','performance','eyes','nex','unet'))
        ticks=[f['tick'] for f in sample['frames']]
        assert ticks and len(ticks)==len(set(ticks)) and all(0<=k<280 for k in ticks)
        for item in sample['frames']:
            assert doc['frames'][item['tick']]==item
            assert item['sha256']==digest(stills/f"frame_{item['tick']:03}.png")
    counts=[0,0]
    stable=blink=pixels=0
    ratios=[]
    for k,item in enumerate(doc['frames']):
        assert (item['tick'],item['role'],item['yaw'])==(k,rows[k,0],rows[k,1])
        delta=(raw(show,previous,k)!=raw(out,doc,k)).any(-1)
        assert int(delta.sum())==item['pixels']
        if rows[k,11]>.04:
            assert item['sha256']==previous['frames'][k]['sha256'] and not delta.any()
            blink+=1
            continue
        if rows[k,1]==0:
            assert not delta.any()
            stable+=1
        if delta.any():
            counts[item['role']]+=1
            pixels+=int(delta.sum())
        # This describes the untapered projection. It does not measure
        # the pupil silhouette seen after the lid and iris masks.
        assert len(item['measured'])==len(item['correction'])==2
        for data,matrix in zip(item['measured'],item['correction'],strict=True):
            ref,plane=oracle(data)
            np.testing.assert_allclose(matrix,ref,rtol=1e-11,atol=1e-11)
            jac=np.reshape(data[:4],(2,2))
            original=np.linalg.cond(plane@jac)
            final=np.linalg.cond(plane@matrix@jac)
            assert final<=original+1e-10
            if abs(item['yaw'])>=25:
                ratios.append((original,final))
    assert min(counts)>0 and stable and blink and ratios
    for name,sha in previous['audio']['stems'].items():
        assert digest(out/(name+'.wav'))==sha==doc['audio']['stems'][name]
    assert digest(out/'film.mp4')==doc['exports']['film.mp4']
    assert audio(show/'film.mp4')==audio(out/'film.mp4')
    proof=verify(out/'master.mkv',out,doc['frames'],out/'resonance.wav')
    assert dict(proof,sha256=digest(out/'master.mkv'))==doc['master']
    print(json.dumps(dict(visible_changes=counts,front=stable,protected_lids=blink,pixels=pixels,
                          eye_samples=len(ratios),median_condition=np.median(ratios,axis=0).tolist(),**proof)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--film',type=Path,nargs=3,metavar=('SET','ACTUAR','IRIS'))
    p.add_argument('--stills',type=Path)
    optics=p.add_mutually_exclusive_group()
    optics.add_argument('--arco',nargs='?',choices=('ambos','borde','sombra'),const='ambos')
    optics.add_argument('--anillo',action='store_true',help='require a separate inner-layer study')
    a=p.parse_args()
    if (a.anillo or a.arco or a.stills) and not a.film:
        p.error('--film required')
    with tempfile.TemporaryDirectory() as t:
        check_recipe()
        check(a.nex.resolve(),Path(t))
    if a.film:
        film(a.nex.resolve(),*a.film,a.stills,a.anillo,a.arco)
