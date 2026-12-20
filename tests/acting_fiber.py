"""Independent scalar colour-line reference and corrupt-input checks for --fibra."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from acting_movie import ROOT,read,sha
from fiber import PROGRAM,fractions,prepare,transmit


def scalar(c,f,b,s):
    def ramp(x):
        u=min(1.,max(0.,x))
        return u*u*(3-2*u)
    v=b-f
    d=c-f
    if v.sum()<=165 or np.dot(v,d)<=0 or not s:
        return [0,0,0]
    t=min(1.,np.dot(v,d)/np.dot(v,v))
    scale=s*ramp((v.sum()-165)/150)*ramp((65-np.linalg.norm(d-v*t))/45)
    light=math.floor(scale*t+.5)
    drop=math.floor(scale*(1-t)*ramp(t/.45)*.94+.5)
    return [light,min(255-light,drop),math.floor(scale+.5)]


def gates(exe):
    rng=np.random.default_rng(5291)
    n=513
    f=rng.integers(5,140,(n,3))
    bg=rng.integers(90,256,(n,3))
    c=np.clip(f+(bg-f)*rng.uniform(-.25,1.3,(n,1))+rng.integers(-38,39,(n,3)),0,255).astype(int)
    strength=rng.integers(0,256,n)
    for i in range(5):
        f[i]=20
        bg[i]=220
        strength[i]=255
    c[:5]=[[20]*3,[220]*3,[120]*3,[255,5,120],[180]*3]
    bg[4]=20
    oracle=np.array([scalar(*row) for row in zip(c,f,bg,strength,strict=True)])
    assert not oracle[[0,3,4]].any() and oracle[1,0]==255 and oracle[2,0]==128
    refusals=0
    for mode in ('run','interpret'):
        actual=fractions(exe,c,f,bg,strength,mode)
        assert np.array_equal(actual,oracle),np.where(actual!=oracle)
        with tempfile.TemporaryDirectory() as td:
            for width in (1,5,1028):
                Image.new('RGB',(width,1)).save(Path(td)/'samples.png')
                result=subprocess.run([exe,mode,PROGRAM],cwd=td,capture_output=True,timeout=40)
                assert result.returncode and not (Path(td)/'fractions.png').exists()
                refusals+=1
    # Transparent, foreground and background-only limits, including
    # a front rain streak and a sample of residual contamination.
    sky=np.full((1,5,3),.14,'f')
    rain=np.full_like(sky,.08)
    a=np.array([[1,1,0,.5,.5]],'f')
    rgb=sky*(1-a[...,None])+a[...,None]*.48+rain
    field=np.array([[[0,0],[1,0],[1,0],[1,0],[.5,.25]]],'f')
    active=transmit(rgb,sky,a,field,rain)
    assert np.array_equal(active,[[False,True,False,True,True]])
    np.testing.assert_allclose(rgb[0,:,0],[.56,.22,.22,.22,.245],rtol=0,atol=1e-7)
    np.testing.assert_array_equal(a,[[1,0,0,0,.25]])
    eyes=[[200,180],[300,180]]
    with tempfile.TemporaryDirectory() as td:
        file=Path(td)/'actor.png'
        for colour in [(190,190,190),(239,217,188),(20,30,40)]:
            Image.new('RGB',(512,512),colour).save(file)
            mask,tag=prepare(exe,file,np.ones((512,512),'f'),eyes)
            assert not mask.any() and tag['pixels']==0
    return dict(reference=n,engines=2,rejected=refusals,uniform=3,limits=5)


def preview(exe,night,take,photos,wide,cache):
    # Test selection against the actual performance rather than a second
    # invocation of the automatic selector. Cold previews may not reuse cache.
    source=read(take/'result.json')
    small=read(photos/'result.json')
    full=read(wide/'result.json')
    assert small['request']==full['request'] and small['preview'] and not full['preview']
    indices=[f['tick'] for f in small['frames']]
    assert len(indices)==8 and sorted(set(indices))==indices==full['reused']
    assert full['request']['fiber']['version']=='nex-fiber/1'
    yaw=np.array([f['signal'][4] for f in source['frames']])
    blink=next(f['tick'] for f in source['frames'] if f['controls'][8]>=.86)
    need={0,len(yaw)-1,int(yaw.argmin()),int(yaw.argmax()),blink-1,blink,blink+1,blink+2}
    assert need<=set(indices)
    base=[ROOT/'plano',night,take,'--nex',exe]
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)/'out'
        for options in (['--fibra','--pelo'],['--muestra','--foto','0'],['-m','--cache',cache],
                        ['--pelo','--foto','0','--cache',cache]):
            bad=subprocess.run([*base,*options,'-o',dest],capture_output=True,text=True,timeout=60)
            assert bad.returncode==2 and not bad.stdout and 'Traceback' not in bad.stderr and not dest.exists()
            if '--cache' in options:
                assert 'different camera or source' in bad.stderr
        # Use a private copy so the actual recovery chain stays intact.
        copy=Path(td)/'cache'
        copy.mkdir()
        slot=f'{indices[0]:03d}'
        shutil.copyfile(cache/'identity.json',copy/'identity.json')
        shutil.copytree(cache/slot,copy/slot)
        (copy/slot/'frame.png').write_bytes(b'invalid')
        bad=subprocess.run([*base,'-fm','-c',copy,'-o',dest],capture_output=True,text=True,timeout=60)
        assert bad.returncode==2 and 'different frame.png' in bad.stderr and not dest.exists()
        cold=json.loads(subprocess.check_output([*base,'--fibra','--foto',','.join(map(str,indices)),
                                                  '-o',dest],timeout=120))
        assert cold==dict(frames=8,reused=0,unet=0,mp4=None)
        for k in indices:
            fn=f'frame_{k:03d}.png'
            assert sha(dest/fn)==sha(photos/fn)==sha(wide/fn)==full['frames'][k]['sha256']
    return dict(ticks=indices,rejected=5,cold=8)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--preview',type=Path,nargs=5,metavar=('NIGHT','TAKE','PHOTOS','WIDE','CACHE'))
    opt=p.parse_args()
    exe=opt.nex.resolve()
    result=gates(exe) if not opt.preview else preview(exe,*opt.preview)
    print(json.dumps(result,separators=(',',':')))
