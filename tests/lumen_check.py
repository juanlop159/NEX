"""Independent SVD oracle, no-spend CLI checks and optional proof of a cold film."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'tools/lumen'
sys.path.insert(0,str(HERE))
from chart import beacon,content,digest,m,orbit,paths
from casting import compile_scene
from lumen_measure import verify


def oracle(base,tex,field):
    h,w,_=base.shape
    th,tw,_=tex.shape
    out=base.copy()
    for j,i in np.ndindex(h,w):
        u,v,a=field[j,i]
        if not a or not (0<=u<=tw and 0<=v<=th):
            continue
        def slope(line,k):
            l=k-1 if k and line[k-1,2]>0 else k
            r=k+1 if k+1<len(line) and line[k+1,2]>0 else k
            return (line[r,:2]-line[l,:2])/max(1,r-l)
        axes,scale,_=np.linalg.svd(np.array([slope(field[j],i),slope(field[:,i],j)]).T)
        def quad(s):
            return np.array([0.]) if s<=1 else np.array([-3,-1,1,3])*min(4,np.sqrt(s*s-1))/8
        samples=[]
        for x in quad(scale[0]):
            for y in quad(scale[1]):
                pos=np.clip(axes@[x,y]+[u-.5,v-.5],[0,0],[tw-1,th-1])
                p,q=pos.astype(int)
                r,s=min(tw-1,p+1),min(th-1,q+1)
                du,dv=pos-[p,q]
                samples.append((1-dv)*((1-du)*tex[q,p]+du*tex[q,r])+dv*((1-du)*tex[s,p]+du*tex[s,r]))
        out[j,i]=(1-a)*base[j,i]+a*np.mean(samples,axis=0)
    return out


def check(nex,work):
    rng=np.random.default_rng(871)
    h,w,th,tw=9,13,28,41
    base=rng.normal(size=(h,w,3)).astype('<f4')
    tex=rng.normal(size=(th,tw,3)).astype('<f4')
    y,x=np.mgrid[:h,:w]
    base.tofile(work/'base.f32')
    tex.tofile(work/'surface.f32')
    def sample(mode):
        return subprocess.run([nex,mode,HERE/'surface.nex',*map(str,(w,h,tw,th))],cwd=work,
                              capture_output=True,timeout=30)
    peak=0
    for z in (.15,1.38,2.22,7.9):
        coords=np.stack([z*x-.43*y+1,.35*x+2.1*y,rng.random((h,w))],axis=-1).astype('<f4')
        coords[2:6,6,2]=0
        coords[7,1,2]=1
        coords.tofile(work/'chart.f32')
        ref=oracle(base.astype(float),tex.astype(float),coords.astype(float))
        outputs=[]
        for mode in ('run','interpret'):
            p=sample(mode)
            assert p.returncode==0,p.stderr
            f=work/'mix.f32'
            actual=np.fromfile(f,'<f4').reshape(h,w,3)
            outputs.append(f.read_bytes())
            f.unlink()
            err=float(np.abs(actual-ref).max())
            assert err<2e-7,err
            peak=max(peak,err)
        assert outputs[0]==outputs[1]
    for bad in [b'',np.full_like(coords,np.nan).tobytes()]:
        (work/'chart.f32').write_bytes(bad)
        for mode in ('run','interpret'):
            assert sample(mode).returncode and not (work/'mix.f32').exists()
    def cli(*args,ok=False):
        p=subprocess.run([ROOT/'lumen','--nex',nex,*args],cwd=work,capture_output=True,timeout=35)
        assert (p.returncode==0)==ok and b'Traceback' not in p.stderr, (p.stdout,p.stderr)
        return json.loads(p.stdout) if ok else p.stderr
    scene='Nai Eli tren'
    assert cli(scene,ok=True)==dict(pair=['nai','eli'],frames=280,max_unet=292)
    assert cli('Ciro Nai muelle cuerdas+pulso','--new','adult man with short hair',ok=True)['max_unet']==358
    assert b'insufficient steps' in cli(scene,'-o','render','--cpu','291')
    for opts in [['--new','existing'],['--actor','ciro'],['--seed','2'],['--from','x'],
                 ['--photos'],['--pause','280'],['-o','render','--cpu','-1'],
                 ['-o','render','--cpu','300','--cache','render/cache']]:
        cli(scene,*opts)
    assert not (work/'render').exists() and not (work/'reparto').exists()
    print('PASS 468 projected points, VM == interpreter, SVD max error',peak,'and CLI contracts')


def cold(nex,root,cache):
    src=root/'scene/control'
    end=root/'scene/final'
    assert verify(src,src,end,root/'scene/picks',root/'paused.json')==147
    base=m.manifest(src/'result.json')
    ident=base['identity']
    assert ident['backend']=='cpu' and ident['nex']==digest(nex)
    assert ident['take']['job']['pair']==['nai','eli'] and ident['casting']['person'] is None
    specs,_,_=compile_scene(nex,ident['take'],None)
    total=0
    for i,(spec,req) in enumerate(specs):
        file=paths(cache,spec)[0]/'plate.json'
        plate=m.manifest(file)
        side=m.manifest(orbit.keypath(cache,spec,req)/'side.json')
        assert side['identity']['backend']==plate['backend']=='cpu'
        assert side['identity']['nex']==plate['nex']==digest(nex)
        assert side['identity']['plate']==digest(file) and ident['inputs'][i]==content(side)
        assert plate['stages'] and all(not r['cached'] and r['unet']>0 for r in plate['stages'])
        count=sum(r['unet'] for r in plate['stages'])+spec['job']['steps']
        assert count==side['plate_steps']==plate['unet']
        assert side['unet']==count+req['job']['steps']-req['start']
        total+=side['unet']
    run,=base['runs']
    assert run['first']==0 and run['count']==280 and 0<total==run['unet']<=292
    assert not beacon.budget(cache,specs)
    print('PASS empty cache,',total,'steps, 43+237, four matching photos, four stems')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--cold',nargs=2,type=Path,metavar=('OUTPUT','CACHE'))
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as root:
        check(a.nex.resolve(),Path(root))
    if a.cold:
        cold(a.nex.resolve(),*a.cold)
