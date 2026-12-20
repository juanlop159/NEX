"""Numerical checks of inner iris transport and linear wet-surface reflections.

Synthetic samples and an open aperture exercise the shader before encoding.
This does not test a fitted actor, temporal continuity or perceived gaze.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/lumen'))
import cap
import tear
from stroma import isolate,split_trace


def rho(hit):
    return np.linalg.norm(hit[:,:2].astype(float),axis=1)*cap.SCALE/(1-cap.DEPTH*(1-1/cap.INDEX))


def check(nex,tmp,source,aim,mode):
    before=source.copy(),aim.copy()
    out=isolate(nex,tmp,source,aim,mode)
    for actual,saved in zip((source,aim),before):
        assert actual.tobytes()==saved.tobytes()
    assert out.shape==source.shape and out.dtype==np.float32
    assert out[:,2:].tobytes()==source[:,2:].tobytes()

    r=np.maximum(rho(source),rho(aim))
    active=(source[:,5]>0)&(aim[:,5]>0)&(r<.78)
    assert out[~active].tobytes()==source[~active].tobytes()
    core=active&(r<=.55)
    np.testing.assert_array_equal(out[core,:2],aim[core,:2])
    # Complementary Hermite basis in binary64, from the outer edge inward.
    t=np.clip((.78-r)/.23,0.,1.)
    weight=np.where(active,3*t**2-2*t**3,0.)[:,None]
    ref=(1-weight)*source[:,:2]+weight*aim[:,:2]
    np.testing.assert_allclose(out[:,:2],ref,rtol=0,atol=8e-8)
    return out,float(np.abs(out[:,:2]-ref).max())


def probes(nex,tmp,mode):
    # Move from either side of the two boundaries, in both radial orders.
    outer=np.r_[.25,.5499,.55,.5501,np.linspace(.56,.77,31),.7799,.78,.7801,1.2]
    r=np.r_[outer,.2*np.ones_like(outer)]
    source=np.tile([0.,-0.,-.6,-0.,.8,.8],(len(r),1)).astype('f')
    aim=np.tile([0.,0.,0.,.8,.6,.6],(len(r),1)).astype('f')
    unit=(1-cap.DEPTH*(1-1/cap.INDEX))/cap.SCALE
    source[:,0]=unit*r
    aim[:,:2]=unit*r[::-1,None]*[-.6,.8]
    # Keep both radii in the core on a miss, so the incidence test matters.
    source[0,5]=aim[-1,5]=0
    for side in range(2):
        for invalid in (-.1,1.01):
            inputs=[source.copy(),aim.copy()]
            inputs[side][2,5]=invalid
            with np.testing.assert_raises(ValueError):
                isolate(nex,tmp,*inputs,mode=mode)
    return check(nex,tmp,source,aim,mode)


def linear(nex,tmp,mode):
    # Two real ray bundles. Only the first front surface supplies light.
    # Each probe has four identical taps. The last supplies the exposure rim.
    x=np.r_[np.linspace(-.7,.7,71),0.]
    n=len(x)
    xy=np.tile(np.column_stack((x,np.zeros(n))),(4,1))
    controls=[[0.,0.,1.,0.,0.,1.]]*2
    shifted=xy+[.06,0.]
    lights=np.array([[-.4*np.sqrt(.96),0,.92,.12,.09],[.4*np.sqrt(.96),0,.92,.08,.09]])
    hits,reflections=cap.trace(nex,tmp,[xy,shifted],controls,mode,stage=(lights,[0.,0.]),separate=True)
    source,aim=hits
    out,error=check(nex,tmp,source,aim,mode)
    assert not np.array_equal(aim[:,2:],source[:,2:])
    if mode=='run':
        # Exercise the worker's packing with two unequal apertures and
        # opposite displacements. Both lamp pairs belong to the raw rays.
        lens=SimpleNamespace(nex=nex,tmp=tmp,light=[lights],angles=[0.,0.])
        grids=[(xy,),(shifted[:-4],)]
        merged,parts=split_trace(lens,0,grids,controls,[shifted,xy[:-4]])
        reverse,_=check(nex,tmp,aim[:-4],source[:-4],mode)
        for i,want in enumerate((out,reverse)):
            assert merged[i].tobytes()==want.tobytes()
            np.testing.assert_array_equal(parts[i],np.array(reflections[i])[:,:len(want)])
    key,fill=reflections[0]
    off=np.zeros_like(key)
    pts=(np.zeros(n,int),np.arange(n))
    field=np.zeros((1,n,7))
    field[:,:,6]=.25
    window=np.full((1,n),.75)
    grid=(pts,xy[:,0]*.6,np.tile(np.r_[np.zeros(n-1),1.3],4),xy)
    row=np.zeros(55)
    row[19]=.34
    old=np.full((n,3),.04)
    eye=(0.,0.,15.,6.,0.)
    tile=SimpleNamespace(sample=lambda u,v:(u*.1,np.ones_like(u)))
    material=(6.,np.array([1.,.9,.7]),tile,(0.,0.))
    film=(np.full(4*n,.8),np.array([0.,0.,1.]),np.tile(old,(4,1)),np.ones(4*n))
    masks=[]
    transmit=tear.transmit

    def observe(film,old,coat,target,hit,mask,*args):
        assert hit[:,2:].tobytes()==source[:,2:].tobytes()
        masks.append(mask.copy())
        return transmit(film,old,coat,target,hit,mask,*args)

    # Switch only reflected paths. Changing diffuse powers would change
    # the pigment too, contaminating the on-minus-off measurement.
    with patch.object(tear,'transmit',observe):
        samples=np.array([[cap.illuminate(old,field,grid,h,pair,eye,row,lights,material,film,window)
                           for pair in ((off,off),(key,off),(off,fill),(key,fill))]
                          for h in (source,out)])
    assert np.all((samples>0)&(samples<1))
    assert len(masks)==8 and all(np.array_equal(m,masks[0]) for m in masks)
    edge=np.clip((1.14-rho(source))/.27,0,1)
    assert np.any((edge>0)&(edge<1))
    np.testing.assert_allclose(masks[0],3*edge**2-2*edge**3,rtol=0,atol=2e-6)
    delta=samples[:,1:]-samples[:,:1]
    np.testing.assert_allclose(delta[0],delta[1],rtol=0,atol=1e-12)
    np.testing.assert_allclose(delta[:,0]+delta[:,1],delta[:,2],rtol=0,atol=1e-12)
    change=np.abs(samples[1,0]-samples[0,0])
    for j,centre in enumerate((-.2,.2)):
        # At the lamp centre the iris, lid and film gates are fully open.
        # Require a real pigment change underneath each distinct glint.
        i=np.argmin(abs(x-centre))
        assert change[i].max()>1e-4 and delta[0,j,i].min()>.01
        assert not delta[0,1-j,i].any()
    return out,dict(rays=len(out),xy_error=error,pigment_change=float(change.max()),
                    lamp_error=float(np.abs(delta[1]-delta[0]).max()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve()
    reports={}
    with tempfile.TemporaryDirectory() as folder:
        for mode in ('run','interpret'):
            tmp=Path(folder)/mode
            tmp.mkdir()
            test,error=probes(exe,tmp,mode)
            traced,report=linear(exe,tmp,mode)
            reports[mode]=dict(report,probes=len(test),probe_error=error)
            data=test.tobytes(),traced.tobytes()
            if mode=='run':
                baseline=data
            else:
                assert data==baseline
    print(json.dumps(reports,separators=(',',':')))
