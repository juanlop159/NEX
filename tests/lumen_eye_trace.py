"""Record each eye before quantization and keep strict host-to-host RGB comparisons."""
import argparse
import json
from pathlib import Path
import platform
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from lumen_eyes import Image, digest
from lumen_rgb import key,raw,receipt,table
import cap
from moment import produce


def trace(exe, scene, cache, out, tick):
    # Use the actual one-frame preview. Capture the inputs and return value
    # of the production shader, leaving projection and rounding untouched.
    out.mkdir()
    a=SimpleNamespace(nex=exe,scene=scene,source=scene/'turn',control=scene/'scene/control',
                      media=scene/'kit',video=True,cache=cache,frames=1,moment=str(tick),
                      wet=True,cornea=True,skin=False,lids_only=False,master=False,out=out,
                      mirada=dict(start=-1,stop=-1,reflection=100))
    original=cap.illuminate
    eyes=[]
    def capture(old,field,grid,hit,reflection,eye,row,lights,material,film,window,exposure,shift):
        result=original(old,field,grid,hit,reflection,eye,row,lights,material,film,window,exposure,shift)
        pts,q,b,rays=grid
        gain,view,rim,valid=film
        values=dict(points=np.stack(pts),field=field[pts],window=window[pts],old=old,
                    q=q,b=b,rays=rays,hit=hit,reflection=np.stack(reflection),lights=lights,
                    gain=gain,view=view,rim=rim,valid=valid,tile=material[2].rgb,linear=result,
                    encoded=255*result**(1/2.2))
        assert all(np.isfinite(v).all() for v in values.values())
        eyes.append(values)
        return result
    with tempfile.TemporaryDirectory(dir=out) as temp,patch.object(cap,'illuminate',capture):
        produce(a,Path(temp))
    assert len(eyes)==2
    with Image.open(out/'focus.png') as image:
        rgb=np.asarray(image)
        assert rgb.shape==(396,704,3)
        for eye in eyes:
            assert np.array_equal(rgb[tuple(eye['points'])],np.rint(eye['encoded']).astype('uint8'))
    np.savez_compressed(out/'eyes.npz',**{f'{j}_{k}':v for j,d in enumerate(eyes) for k,v in d.items()})
    return dict(tick=tick,host=platform.machine(),python=platform.python_version(),numpy=np.__version__,
                opencv=cv2.__version__,exe=digest(exe),rgb=key(rgb),buffers=digest(out/'eyes.npz'))


def compare(first,second):
    def pixels(root):
        with Image.open(root/'focus.png') as im:
            assert im.mode=='RGB' and im.size==(704,396)
            return np.array(im)
    a,b=pixels(first),pixels(second)
    changed=np.any(a!=b,axis=2)
    diff={}
    with np.load(first/'eyes.npz',allow_pickle=False) as x,np.load(second/'eyes.npz',allow_pickle=False) as y:
        assert set(x)==set(y)
        for k in x:
            v,w=x[k],y[k]
            if v.shape!=w.shape:
                diff[k]=dict(shapes=[v.shape,w.shape])
            elif not np.array_equal(v,w):
                diff[k]=dict(elements=int(np.sum(v!=w)),peak=float(np.max(np.abs(v.astype(float)-w.astype(float)))))
    pixels=[dict(y=int(i),x=int(j),left=a[i,j].tolist(),right=b[i,j].tolist())
            for i,j in np.argwhere(changed)[:32]]
    return dict(changed=int(changed.sum()),examples=pixels,buffers=diff)


def audit(turn,reference,archive):
    expected=table(reference.parent,reference.name)
    got=table(archive)
    current=receipt(turn)
    assert (turn/'result.json').read_bytes()==(archive/'result.json').read_bytes()
    different=[]
    for i,(a,b) in enumerate(zip(expected,got,strict=True)):
        if a!=b:
            assert key(raw(turn,current,i))==b
            filename=f'frame_{i:03d}.png'
            with (archive/filename).open('xb') as f:
                f.write((turn/filename).read_bytes())
            different.append(i)
    return dict(equal=280-len(different),different=different)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trace',nargs=4,type=Path,metavar=('NEX','SCENE','CAST','OUT'))
    mode.add_argument('--compare',nargs=2,type=Path,metavar=('LEFT','RIGHT'))
    mode.add_argument('--audit',nargs=3,type=Path,metavar=('TURN','REFERENCE','ARCHIVE'))
    p.add_argument('--tick',type=int,default=180)
    args=p.parse_args()
    if args.trace:
        report=trace(*(t.resolve() for t in args.trace),args.tick)
    elif args.compare:
        report=compare(*args.compare)
    else:
        report=audit(*args.audit)
    print(json.dumps(report,separators=(',',':'),allow_nan=False))
    if report.get('different') or report.get('changed'):
        raise SystemExit(3)
