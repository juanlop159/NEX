"""Regression for the neutral neural image from Ubuntu ARM run 50644763217."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'tools/acting/measurements/iris_edges'
PROGRAM=ROOT/'tools/acting/iris.nex'


def probe(exe):
    receipt=json.loads((DATA/'origin.json').read_text())
    path=DATA/'subject.png'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']==(
        '09cda4436d174a56f5e6bbcafd400356fabcd8da553b6dbf84a85403a68ae625')
    with Image.open(path) as img:
        pixels=np.array(img.convert('RGB'))
    boxes=receipt['apertures']
    prior=receipt['centres']
    targets=np.array([[247.,179.],[331.,170.]])
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)

        def run(image,mirror=False):
            if mirror:
                lids=[[512-x,y,w,h,-t] for x,y,w,h,t in reversed(boxes)]
                eyes=[[512-x,y,r] for x,y,r in reversed(prior)]
                image=image[:,::-1]
            else:
                lids,eyes=boxes,prior
            (tmp/'pair.json').write_text(json.dumps([lids,eyes]))
            Image.fromarray(image).save(tmp/'subject.png')
            def measure(mode):
                return subprocess.check_output([exe,mode,PROGRAM],cwd=tmp,timeout=90)
            data=measure('run')
            assert data==measure('interpret')
            lines=data.splitlines()
            assert len(lines)==3 and lines[-1] in (b'0',b'1')
            rows=np.array([np.fromstring(line[1:-1],sep=' ') for line in lines[:2]])
            assert rows.shape==(2,6) and np.isfinite(rows).all()
            if mirror:
                rows=rows[::-1].copy()
                rows[:,0]=512-rows[:,0]
            return rows,int(lines[-1])

        seen=[]
        for mirror in (False,True):
            centres,ok=run(pixels,mirror)
            assert ok,(mirror,centres)
            original=np.array(receipt['candidates'])
            assert original[0,5]>=4 and 0<original[1,5]<4
            assert np.allclose(centres[0],original[0],rtol=0,atol=1e-8)
            assert centres[1,0]-receipt['centres'][1][0]>10
            assert (centres[:,3:] >= [20,3,4]).all()
            assert max(np.linalg.norm(centres[:,:2]-targets,axis=1))<3
            seen.append(centres)
        assert abs(seen[0][:,:3]-seen[1][:,:3]).max()<1e-5
        missing=pixels.copy()
        missing[135:205,276:376]=120
        mono=pixels.copy()
        mono[...,0]=130
        noise=np.full_like(pixels,128)
        noise[150:200:4]=27
        for bad in (missing,mono,noise):
            _,ok=run(bad)
            assert not ok
    return dict(centres=seen[0].tolist(),mirror=True,engines=2,negative=3)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    args=parser.parse_args()
    print(json.dumps(probe(args.exe.resolve())))
