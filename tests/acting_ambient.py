"""Analytic lighting oracle, bad inputs, optical occlusion and neutral cloth controls."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from acting_movie import ROOT
from ambient import coefficients,corneas,evaluate,fringe,sample,soften_highlights


def oracle():
    # Independent batch integral by rays, without building the renderer's
    # Cartesian expansion. Check truncation error separately from arithmetic.
    y,x=np.mgrid[0:4,0:4]
    rays=np.stack((.38+.27*x,.44*y-.91,x*0+.58),axis=2).reshape(16,3)
    return rays/np.linalg.norm(rays,axis=1,keepdims=True)


def test(exe):
    rng=np.random.default_rng(1912)
    rows=rng.uniform(size=(8,16,3))
    rows[0]=0
    rows[1]=1
    rows[2]=np.eye(16,3)
    arguments=rows.reshape(len(rows),48).tolist()
    normal=rng.normal(size=(32,32,3))
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    error=0.
    truncation=0.
    for side in (-1,1):
        screen=rng.uniform(size=(504,896,3)).astype('f')
        blind=screen.copy()
        blind[:,slice(0,512) if side==1 else slice(384,None)]=1
        assert sample(blind,side)==sample(screen,side)
        a=coefficients(exe,side,arguments)
        b=coefficients(exe,side,arguments,'interpret')
        assert np.allclose(a,b,atol=1e-12,rtol=0)
        dot=normal@(oracle()*[side,1,1]).T
        kernel=.25+.5*dot+.3125*(3*dot**2-1)/2
        for row,coeff in zip(rows,a,strict=True):
            got=evaluate(coeff,normal)
            error=max(error,float(abs(got-kernel@row/16).max()))
            truncation=max(truncation,float(abs(got-np.maximum(dot,0)@row/16).max()))
    assert error<1e-12 and 0<truncation<=.09375
    bad=0
    for side,items in ((0,arguments),(2,arguments),(1,[]),(-1,[[0]*47]),
                       (1,[[-.001]*48]),(1,[[1.01]*48]),(1,[[0]*48]*281)):
        try:
            coefficients(exe,side,items)
        except subprocess.CalledProcessError:
            bad+=1
        else:
            raise AssertionError('invalid ambient sample accepted')
    # A single eye in a uniform field. Reflection flips as the wall moves to
    # the opposite side, nowhere outside the visible aperture, zero at closure.
    y,x=np.mgrid[-20:21,-30:31]
    uv=np.stack([x,y],axis=2).astype('f')
    surface=np.zeros((*x.shape,3),'f')
    scene=np.full((504,896,3),.6,'f')
    box=[[0,0,20,7,0]]
    radii=[[0,0,10]]
    def reflection(side,close):
        row=[0]*9
        row[8]=close
        return corneas(surface,uv,box,radii,row,side,scene)
    left,right=reflection(-1,0),reflection(1,0)
    assert np.allclose(left[:,::-1],right,rtol=0,atol=1e-7)
    assert not right[x<=0].any() and right.max()>.03
    assert not right[abs(y)>=7*(1-(x/20)**2)].any()
    assert not reflection(1,.86).any() and not reflection(-1,1).any()
    assert 0<reflection(1,.53).sum()<right.sum()
    assert not corneas(surface,uv,box,radii,[0]*9,1,0*scene).any()
    # White clothing, pure red seam and no pale exterior are negative controls.
    rig={'eyes':[[190,180],[280,180]],'mouth':[230,270]}
    alpha=np.zeros((512,512),'f')
    alpha[:,65:448]=1
    for color in ([240,240,240],[120,0,0],[80,80,80]):
        rgb=np.full((*alpha.shape,3),255,np.uint8)
        rgb[alpha==1]=color
        guard=fringe(rgb,alpha,rig)
        assert guard is None or not len(guard[0])
    rgb[:,441:448]=205
    guard=fringe(rgb,alpha,rig)
    assert len(guard[0])>0 and (guard[0]>310).all()
    # Stationary saturated studio light on the far shoulder. Broad, bright
    # stripes should react to room energy without crushing local contrast.
    y,x=np.mgrid[:180,:240]
    coords=np.stack((x,y),axis=-1).astype('f')
    code=185+12*(x%2)
    fabric=np.repeat((code[...,None].astype('f')/255)**2.2,3,axis=2)
    rain=np.full_like(fabric,.01)
    layer=np.ones_like(x,dtype='f')
    layer[:10]=0
    side_eyes=[[90,50,10],[150,50,10]]
    outputs=[]
    for level in (0.,.1):
        capture=fabric+rain
        soften_highlights(capture,coords,side_eyes,1,level,layer,rain)
        assert np.array_equal(capture[:10],(fabric+rain)[:10])
        assert np.array_equal(capture[:,75:],(fabric+rain)[:,75:])
        outputs.append(((capture-rain)[40,:40,0]**(1/2.2))*255)
    dim,lit=outputs
    assert 15<(lit-dim).mean()<25 and abs(np.mean(abs(np.diff(dim)))-12)<.01
    print(json.dumps(dict(engines=2,rays=16,normals=normal.size//3,invalid=bad,arithmetic=error,
                          max_cosine_error=truncation,closed=0,mirror=True,cloth_controls=3)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    test(parser.parse_args().nex.resolve())
