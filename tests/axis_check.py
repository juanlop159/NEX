"""Exercise the hosted raster, forward eye geometry and archived incremental media."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/axis'))
from direct import timeline,change,orbit,m,require,digest,sources,HERE
from volume import skeleton,grid

ACTION=dict(nod=0,peak=60,pace=1,amplitude=1)
BRIEF='Nai Eli tren/asiente/pad'


def verify_rays(rows):
    # Independently carry both rays and their origins forward, with a
    # homogeneous transform about the ear pivot in interocular units.
    distances=[]
    for row in rows:
        a,b,c=np.deg2rad(row[[1,34,35]])
        u,v,w=np.cos([a,b,c])
        i,j,k=np.sin([a,b,c])
        yaw=np.array([[u,0,i],[0,1,0],[-i,0,u]])
        pitch=np.array([[1,0,0],[0,v,j],[0,-j,v]])
        roll=np.array([[w,-k,0],[k,w,0],[0,0,1]])
        center=np.array([0,.42,0])
        for eye,ray in enumerate((row[44:47],row[47:50])):
            origin=roll@pitch@(yaw@[eye-.5,0,.94]-center)+center+[*row[36:38],0]
            direction=roll@pitch@yaw@ray
            vector=row[2:5]-origin
            assert abs(np.linalg.norm(direction)-1)<1e-10 and direction@vector>0
            distances.append(float(np.linalg.norm(np.cross(direction,vector))))
    assert max(distances)<1e-9
    return max(distances)


def bridge(nex):
    subprocess.run([nex,'run',ROOT/'tests/studio_raster.nex'],check=True)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        def run(vertices,indices):
            np.asarray(vertices,'<f4').tofile(root/'v.f32')
            np.asarray(indices,'<f4').tofile(root/'i.f32')
            return subprocess.run([nex,'run',HERE/'raster.nex','17','13','5'],
                                  cwd=root,capture_output=True,timeout=20)
        # z = 1-x/4+y/2, attributes x and y. A second plane covers
        # the lower z samples, with a different ordering of its vertices.
        y,x=np.mgrid[:2,:2]
        x=x*24-3
        y=y*18-2
        front=np.stack((x,y,1-x/4+y/2,x,y),axis=2)
        back=front.copy()
        back[...,2:]=[2,-4,5]
        vertices=np.stack((front,back))
        indices=np.r_[grid((2,2),0),grid((2,2),4)[::-1]]
        assert run(vertices,indices).returncode==0
        data=np.fromfile(root/'out.f32','<f4').reshape(13,17,4)
        y,x=np.mgrid[:13,:17]+.5
        z=1-x/4+y/2
        assert np.array_equal(data[...,0]<=2,z>=2) and data[...,0].min()>0
        assert np.array_equal(data[...,1],np.maximum(2,z))
        assert np.array_equal(data[...,2],np.where(z>=2,x,-4))
        assert np.array_equal(data[...,3],np.where(z>=2,y,5))
        for bad in ([-1,1,2],[0,1,8],[1.5,2,3],[1,2]):
            assert run(vertices,bad).returncode!=0
        for bad in (np.nan,np.inf,100001):
            test=vertices.astype(float)
            test.flat[0]=bad
            assert run(test,indices).returncode!=0


def contracts(nex):
    bridge(nex)
    job=orbit.brief(nex,'Nai Eli tren')
    specs,r,cue=timeline(nex,job,ACTION)
    _,fixed,_=timeline(nex,job,dict(ACTION,amplitude=0))
    assert np.all(fixed[:,34:42]==0) and np.max(abs(fixed[:,44:]-fixed[:,5:11]))<1e-10
    assert r.shape==(280,50) and np.max(abs(r[:,38]))>10 and np.max(abs(r[:,39]))>6
    assert np.array_equal(r[:,33],r[:,0]) and np.array_equal(r[:,32],np.arange(280))
    assert 0<np.argmax(abs(r[:82,38])>5)<np.argmax(abs(r[:82,39])>3)
    j,a=change(job,ACTION,'asiente')
    _,nod,music=timeline(nex,j,a)
    assert np.array_equal(np.flatnonzero((r!=nod).any(axis=1)),np.arange(107,132))
    assert music['notes'][:-1]==cue['notes'] and music['notes'][-1][0]==116
    assert np.max(nod[:,34]-r[:,34])>=4.399
    err=max(map(verify_rays,[r,nod,fixed]))
    for what in [dict(nod=True),dict(peak=999),dict(pace=0),dict(amplitude=1.5)]:
        try:
            skeleton(nex,job,dict(ACTION,**what))
        except ValueError:
            continue
        raise AssertionError(what)
    with tempfile.TemporaryDirectory() as d:
        dest=Path(d)/'take'
        def call(line,*rest):
            return subprocess.run([sys.executable,'-B',HERE/'direct.py',line,'--nex',nex,
                  '--out',dest,*rest],capture_output=True,timeout=35)
        preview=call(BRIEF)
        assert preview.returncode==0 and json.loads(preview.stdout)['changed']==[25,0]
        for bad in ['Nai Eli tren/asiente/asiente',BRIEF+'/bogus','Nai Eli tren//pad','Nai Nai tren']:
            assert call(bad,'--audio').returncode!=0 and not dest.exists()
        dest.with_name('take-3').mkdir()
        assert call(BRIEF,'--audio').returncode!=0 and not dest.exists()
    print('PASS hosted raster, f32, invalid layouts, 1680 eye rays, edits and conflicts',err)


# Scores may differ by floating point roundoff between NumPy builds.
def verify(x,y):
    if type(x) is dict:
        assert x.keys()==y.keys()
        for key in x:
            verify(x[key],y[key])
    elif type(x) is list:
        assert len(x)==len(y)
        for a,b in zip(x,y):
            verify(a,b)
    elif type(x) is float:
        assert abs(x-y)<1e-6
    else:
        assert x==y


def study(nex,probe):
    root=HERE/'study'
    lines=(root/'SHA256SUMS').read_text().splitlines()
    paths=set()
    for line in lines:
        h,p=line.split('  ')
        assert p not in paths and not Path(p).is_absolute() and '..' not in Path(p).parts
        assert digest(root/p)==h
        paths.add(p)
    assert paths=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()
                   and p.name not in ('.DS_Store','SHA256SUMS')}
    movies=[]
    for name in ('station','station-2','station-3','pier'):
        folder=root/name
        doc=m.manifest(folder/'result.json')
        movies.append(doc)
        ident=doc['identity']
        assert ident['sources']==sources() and doc['exports']['film.mp4']==digest(folder/'film.mp4')
        assert len(doc['frames'])==280
        _,rows,cue=timeline(nex,ident['job'],ident['performance'])
        verify_rays(rows)
        assert len(cue['notes'])==len(m.manifest(folder/'cue.json')['notes'])
        for k,f in enumerate(doc['frames']):
            assert f['tick']==k and f['role']==rows[k,0] and abs(f['yaw']-rows[k,1])<1e-9
            assert min(f['layers'])>0 and sum(f['layers'])<=352*198
            p=folder/f'frame_{k:03d}.png'
            if p.exists():
                assert f['sha256']==digest(p)
        assert all(r['unet']==0 for r in doc['runs'])
    for i,count in [(1,255),(2,280)]:
        a,b=movies[i-1:i+1]
        same=[k for k,(x,y) in enumerate(zip(a['frames'],b['frames'])) if x==y]
        assert same==b['runs'][0]['copied'] and len(same)==count
        assert a['audio']['stems']['music']!=b['audio']['stems']['music']
    assert [r['first'] for r in movies[3]['runs']]==[0,45]
    assert m.manifest(root/'pause.json')['frames']==movies[3]['frames'][:45]
    cpu=m.manifest(root/'cpu.json')
    assert len(cpu['frames'])==280 and cpu['audio']['stems']==movies[0]['audio']['stems']
    measurements=m.manifest(root/'measure.json')
    assert measurements['cpu']['stems_identical'] and measurements['cpu']['max']<=1
    assert len(measurements['cpu']['ticks'])==280
    for name in ('crossing','reply','control-pier','control-station','static-pier','static-station'):
        folder=root/name
        doc=m.manifest(folder/'result.json')
        for f in doc['frames']:
            path=folder/('frame_%03d.png'%f['tick'])
            if path.exists():
                assert digest(path)==f['sha256']
    from axis_measure import measure
    actual=measure(nex,root)
    for name in ('station','station-2','pier'):
        assert actual[name].pop('max_miss')<1e-9
        measurements[name].pop('max_miss')
        for ext in ('decoded','obs'):
            assert not actual[name][ext]['missing']
            assert len(actual[name][ext]['blinks'])==6
    for key in ('station','pier'):
        tag='seek-'+key+'.json'
        original=m.manifest(root/key/'result.json')
        rows=m.manifest(root/tag)['frames']
        assert all(original['frames'][x['tick']]==x for x in rows)
        assert len(rows)==25
    for name in ('station','station-2','pier','crossing','reply'):
        verify(actual[name],measurements[name])
    assert actual['turns']==measurements['turns']
    from axis_lighting import measure as light_measures
    verify(light_measures(root,root/'lights'),m.manifest(root/'lights.json'))
    lamp=m.manifest(root/'hold/lamp.json')
    assert lamp['source']==digest(HERE/'lamp/hold.py')
    assert lamp['parent']==digest(root/'station/result.json')
    assert lamp['changed']==list(range(146,211)) and lamp['audio']['stems']==movies[0]['audio']['stems']
    assert lamp['exports']['film.mp4']==digest(root/'hold/film.mp4') and len(lamp['frames'])==280
    for k,(a,b) in enumerate(zip(movies[0]['frames'],lamp['frames'])):
        assert (a!=b)==(k in lamp['changed'])
    if probe:
        from axis_hold import evaluate
        from axis_measure import media
        decoded=evaluate(root,True)
        verify(decoded,m.manifest(root/'hold/decoded.json'))
        assert media(root)==measurements['audio']
        print('MP4',decoded['station']['all'],decoded['hold']['all'],'of 65')
    print('TEXTURE /8',actual['turns'])
    print('PASS',len(paths),'files, 1120 frames in manifests, pause, 535 copied frames and CPU receipt')


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--study',action='store_true')
    p.add_argument('--probe',action='store_true')
    if not __debug__:
        raise SystemExit('enable assertions')
    a=p.parse_args()
    contracts(a.nex.resolve())
    if a.study or a.probe:
        study(a.nex.resolve(),a.probe)
