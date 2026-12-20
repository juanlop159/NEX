"""Compare visibility against exact grids and an independent finite difference oracle."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess

import numpy as np

CLI=Path(__file__).resolve().parents[1]/'encuadre'
visibility=runpy.run_path(str(CLI))['visibility']


def oracle(tiles):
    p=tiles.astype('int64')
    rgb,background=p[:,:,:3],p[:,:,3]
    total=weighted=0
    for axis in (0,1):
        delta=np.abs(np.diff(rgb,axis=axis)).sum(2)
        edge=background if axis==0 else background.T
        weight=np.minimum(edge[1:],edge[:-1])
        total+=int(delta.sum())
        weighted+=int((delta*(weight if axis==0 else weight.T)).sum())
    return dict(area=round(int(background.sum())*100/(4096*255),1),
                contrast=round(weighted*100/(total*255),1) if total else None)


def verify(nex):
    uniform=np.full((64,64,4),255,np.uint8)
    split=uniform.copy()
    split[:,:32,:3]=0
    hidden=split.copy()
    hidden[:,31,3]=0
    top=split.transpose(1,0,2).copy()
    top[:32,:,3]=128
    noise=np.random.default_rng(780).integers(0,256,size=split.shape,dtype=np.uint8)
    for tiles,expected in zip((uniform,split,hidden,top,noise),(None,100.,0.,50.2,oracle(noise)['contrast']),strict=True):
        result=oracle(tiles)
        assert result['contrast']==expected
        for mode in ('run','interpret'):
            assert visibility(nex,tiles,mode)==result
    for invalid in ([0]*16,[-1]*16384,[256]*16384):
        try:
            visibility(nex,np.array(invalid))
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('accepted invalid grid')
    return dict(cases=5,engines=2,invalid=3)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.nex.resolve())))
