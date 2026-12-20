"""Independent FIR and compositing checks for the material filters."""
from pathlib import Path
import sys
import tempfile

import numpy as np

from lumen_eyes import HERE
from surface_detail import observe,energy


def conv(x,sigma):
    r=round(1+8*sigma)//2
    a=np.arange(-r,r+1,dtype='d')
    weights=np.exp(-.5*(a/sigma)**2)
    def convolve(y):
        return np.convolve(np.pad(y,r,mode='reflect'),weights/weights.sum(),'valid')
    return np.apply_along_axis(convolve,0,np.apply_along_axis(convolve,1,x))


def check(nex):
    rng=np.random.default_rng(72231)
    h,w=44,52
    y,x=np.indices((h,w))
    rgb=rng.integers(256,size=(h,w,3)).astype('f')
    # A unit chart has an exact one-texel footprint including the boundary.
    mass=rng.random((h,w),dtype='f')
    mass[14:21,7:17]=0
    coords=np.stack((x+.5,y+.5,mass),-1)
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        out=observe(nex,tmp,rgb,coords,trace=True)
        m=np.fromfile(tmp/'log.f32','<f4').reshape(h,w,3)
        signal=np.log(32.+rgb.astype('d')@[.299,.587,.114])
        expected=np.stack([signal,signal**2,np.ones_like(signal)],-1)
        assert np.array_equal(m,expected.astype('f'))
        assert np.array_equal(out,observe(nex,tmp,rgb,coords,'interpret'))
        original=np.fromfile(tmp/'mapped.f32','<f4').reshape(512,512,3)
        assert np.array_equal(original[:h,:w],(expected*mass[...,None]).astype('f'))
        assert not original[h:].any() and not original[:,w:].any()
        # Compare with a double precision solution on an extended zero
        # field. Padding is wider than the largest convolution radius.
        pad=lambda t:np.pad(t,((0,32),(0,32)))
        cov=pad(mass.astype('d'))
        num=pad(mass*signal)
        def normalized(s):
            return conv(num,s)/np.maximum(1.e-4,conv(cov,s))
        diff=np.clip(normalized(.6)-normalized(3.5),-.12,.12)
        def ease(t):
            t=np.clip(t,0,1)
            return (3-2*t)*t*t
        weight=ease((conv(cov,2)-.08)/.5)*ease((cov-.05)/.5)
        ref=np.stack((diff*weight,diff**2*weight,weight),-1)[:h,:w].astype('f')
        assert np.array_equal(out[:h,:w],ref)
        assert not out[h:].any() and not out[:,w:].any()
        assert np.array_equal(energy(nex,tmp,mass),conv(mass.astype('d'),7).astype('f'))
        assert np.array_equal(energy(nex,tmp,mass),energy(nex,tmp,mass,'interpret'))
        assert not observe(nex,tmp,rgb,np.zeros_like(coords)).any()
        print('PASS both engines, direct log, registered moments, signed band and energy',h*w)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    check(Path(sys.argv[1]).resolve())
