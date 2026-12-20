"""Isolate the corneal shader on a saved neural portrait. No neural replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from performance import compile_take,geometry,glints,rgb8
from registration import register


def compare(exe,data,out):
    m=json.loads((data/'origin.json').read_text())
    path=data/'subject.png'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
    with Image.open(path) as img:
        x=(np.asarray(img.convert('RGB'),dtype='f')/255)**2.2
    rig=dict(eyes=m['apertures'])
    style=dict(eyes=m['centres'],pigment=[.89,.73,.51,.39])
    fixed,corrected,iris=register(exe,path,rig,style,dict(applied=False))
    assert iris['applied'] and iris['status']=='bilateral'
    plan,_,rows,signals,_=compile_take(exe,'izq15 duda der12 alerta frente calma pad',1,2654,False)
    rays=geometry(exe,signals[:-1])
    y,u=np.indices((256,256),dtype='f')*2+1
    uv=np.stack((u,y),axis=-1)
    out.mkdir()
    measurements=[]
    for k in (0,23,54,76,130):
        plates=[]
        for label,boxes,pigment in [('base',rig,style),('variant',fixed,corrected)]:
            linear=x.copy()
            glints(linear,uv,boxes,pigment,rows[k],signals[k],rays[k])
            plate=Image.fromarray(rgb8(np.maximum(linear,0)**(1/2.2)))
            plates.append(np.asarray(plate,dtype=float))
            plate.save(out/f'{label}_{k:03d}.png')
            crop=plate.crop((192,142,384,206))
            crop.resize((768,256),Image.Resampling.NEAREST).save(out/f'{label}_{k:03d}_eyes.png')
        a,b=plates
        y,x0=np.where((a!=b).any(axis=-1))
        # The union includes the misplaced pupil we are removing. Register
        # in lid coordinates, as in acting_iris, not around the new pupil alone.
        valid=np.zeros(len(y),dtype=bool)
        for cx,cy,w,h,roll in rig['eyes']+fixed['eyes']:
            dx=x0+.5-cx
            dy=y+.5-cy
            along=dx*np.cos(roll)+dy*np.sin(roll)
            across=dy*np.cos(roll)-dx*np.sin(roll)
            valid|=(abs(along)<w)&(abs(across)<1.5*h)
        assert valid.all()
        if rows[k][8]>=.86:
            assert (out/f'base_{k:03d}.png').read_bytes()==(out/f'variant_{k:03d}.png').read_bytes()
            continue
        # Fixed 4 by 4 patches marked on the source and failed ARM portrait.
        def patch(x):
            return (b[167:171,x-2:x+2]-a[167:171,x-2:x+2]).mean()
        measurements.append(dict(tick=k,pixels=len(y),old_site_gain=patch(318),iris_drop=-patch(331)))
    assert len(measurements)==4
    for key in ('old_site_gain','iris_drop'):
        assert np.median([s[key] for s in measurements])>0
    print(json.dumps(dict(iris=iris,plan=plan,samples=measurements)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('exe',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    compare(args.exe.resolve(),args.data,args.out)
