"""Hash intermediate buffers from a portable take, before RGB rounding.

The original seven views remain comparable to #202 and #203. Use --tick
to trace geometry on other frames of the same actor, e.g. a frame where
the final RGB differs. Compare the JSON files with lumen_skin_compare.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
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


def projection(chart,row):
    """Observe the existing raster files before the next draw replaces them."""
    field=full(chart.sample(row))
    mask=region(field,chart.rig)
    coords=np.dstack((field[...,2:4],mask))
    # axis/volume.py writes one 13-float record per vertex. Ignore the
    # side plate and normal, which are unused by this detail pass.
    body=chart.body
    raster=body.raster.raster
    vertices=np.fromfile(raster.root/'v.f32','<f4').reshape(raster.count,13)
    h,w=body.skin.shape
    result=np.fromfile(raster.root/'out.f32','<f4').reshape(h,w,12)
    assert np.array_equal(result[...,0],body.raster.ids)
    assert np.array_equal(result[...,1],body.raster.z)
    # img_splat ignores neighbours with zero coverage. Keep the footprint
    # and its active coordinates separately from the full input buffers.
    wire=coords.astype('<f4')
    active=wire[...,2]>0
    stages=dict(vertices=key(vertices[:,[0,1,2,3,4,10,11,12]]),
                triangle=key(result[...,0]),depth=key(result[...,1]),
                rest=key(result[...,2:4]),surface=key(result[...,9:12]),
                uv=key(body.uv),skin=key(body.skin),shadow=key(body.dark),
                expression=key(field[...,2:4]),gate=key(field[...,4]),
                coverage=key(active),mask32=key(wire[...,2]),
                active_xy=key(wire[active,:2]),active_shadow=key(field[...,6][active]),
                chart32=key(wire))
    return field,mask,coords,stages


def trace(exe,scene,cache,job,tmp,ticks=()):
    ctrl=scene/'scene/control'
    root,specs,rows,_=control(exe,ctrl)
    source=scene/'turn/result.json'
    parent=m.manifest(source)
    doc=m.manifest(job/'result.json')
    link=doc['identity']['continuity']
    assert link['input']=='decoded-h264' and link['skin']
    assert link['parent']==digest(source) and link['control']==digest(ctrl/'result.json')
    scripts=Path(__file__).resolve().parents[1]/'tools/lumen'
    # Other passes can change the shared driver without affecting skin.
    # Record those discrepancies separately, never silently claim an
    # exact replay. Keep the original renderer and atlas requirements.
    names=('surface_detail.py','band.nex','chart.py','ocular.py','light.py','eyelid.py')
    actual={name:digest(scripts/name) for name in names}
    changed=[name for name in names if actual[name]!=link['programs'][name]]
    assert 'surface_detail.py' not in changed
    assert parent['exports']['film.mp4']==digest(scene/'kit/film.mp4')
    assert all(0<=k<len(rows) and rows[k,0]==0 for k in ticks),'tick outside the first actor'
    args=SimpleNamespace(video=True,media=scene/'kit')
    _,load,hashes=frames(args,parent,tmp/'video')
    assert content(hashes)==link['frames']
    chart=Geometry(exe,cache,root['identity'],specs,0,doc['identity']['lumen']['subject'])
    try:
        material=Detail(exe,tmp,chart,rows,load)
        assert doc['material']==dict(views=material.views,covered=material.covered,atlas=key(material.atlas))
        result,geometry={},{}
        for k in material.views:
            rgb=load(k)
            field,mask,coords,geometry[k]=projection(chart,rows[k])
            filtered=observe(exe,tmp,rgb,coords,trace=True)
            assert digest(tmp/'chart.f32')==geometry[k]['chart32']
            signal=np.fromfile(tmp/'log.f32','<f4').reshape(rgb.shape)
            mapped=np.fromfile(tmp/'mapped.f32','<f4').reshape(512,512,3)
            result[k]=dict(rgb=key(rgb),field=key(field),mask=key(mask),
                           log=key(signal[...,0]),deposit=key(mapped),band=key(filtered))
        for k in sorted(set(ticks)-set(material.views)):
            geometry[k]=projection(chart,rows[k])[-1]
        host=dict(system=platform.system(),machine=platform.machine(),
                  optimized=cv2.useOptimized(),ipp=cv2.ipp.useIPP() if hasattr(cv2,'ipp') else None)
        source={k:link[k] for k in ('parent','control','frames','input')}
        return dict(material=doc['material'],views=result,numpy=np.__version__,opencv=cv2.__version__,
                    host=host,source=source,programs=content(link['programs']),
                    trace_programs=content(actual),changed=changed,
                    render_nex=link['nex'],trace_nex=digest(exe),geometry=geometry)
    finally:
        chart.close()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('nex','scene','cache','skin_turn'):
        p.add_argument(k,type=Path)
    p.add_argument('--tick',type=int,action='append',default=[],help='extra geometry frame, repeatable')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(trace(a.nex.resolve(),a.scene,a.cache,a.skin_turn,Path(tmp),a.tick),separators=(',',':')))
