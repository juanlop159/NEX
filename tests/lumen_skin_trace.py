"""Hash intermediate buffers from a portable take, before RGB rounding."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

from lumen_eyes import Geometry,control,digest,m
from chart import full,content
from ocular import frames
from surface_detail import Detail,region,observe


def key(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def trace(exe,scene,cache,job,tmp):
    ctrl=scene/'scene/control'
    root,specs,rows,_=control(exe,ctrl)
    source=scene/'turn/result.json'
    parent=m.manifest(source)
    doc=m.manifest(job/'result.json')
    link=doc['identity']['continuity']
    assert link['input']=='decoded-h264' and link['skin']
    assert link['parent']==digest(source) and link['control']==digest(ctrl/'result.json')
    assert link['programs']['surface_detail.py']==digest(Path(__file__).resolve().parents[1]/'tools/lumen/surface_detail.py')
    assert parent['exports']['film.mp4']==digest(scene/'kit/film.mp4')
    args=SimpleNamespace(video=True,media=scene/'kit')
    _,load,hashes=frames(args,parent,tmp/'video')
    assert content(hashes)==link['frames']
    chart=Geometry(exe,cache,root['identity'],specs,0,doc['identity']['lumen']['subject'])
    try:
        material=Detail(exe,tmp,chart,rows,load)
        assert doc['material']==dict(views=material.views,covered=material.covered,atlas=key(material.atlas))
        result={}
        for k in material.views:
            rgb=load(k)
            field=full(chart.sample(rows[k]))
            mask=region(field,chart.rig)
            coords=np.dstack((field[...,2:4],mask))
            filtered=observe(exe,tmp,rgb,coords,trace=True)
            signal=np.fromfile(tmp/'log.f32','<f4').reshape(rgb.shape)
            mapped=np.fromfile(tmp/'mapped.f32','<f4').reshape(512,512,3)
            result[k]=dict(rgb=key(rgb),field=key(field),mask=key(mask),
                           log=key(signal[...,0]),deposit=key(mapped),band=key(filtered))
        return dict(material=doc['material'],views=result,numpy=np.__version__,opencv=cv2.__version__)
    finally:
        chart.close()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('nex','scene','cache','skin_turn'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(trace(a.nex.resolve(),a.scene,a.cache,a.skin_turn,Path(tmp)),separators=(',',':')))
