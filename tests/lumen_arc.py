"""Independent lid geometry and linear-light checks for the two NEX engines."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/lumen'))
import arc
import cap
import tear

Q=np.arange(-64,65)/64
EYES=[[.47,.34,.12,-.54],[.39,.3,-.07,-.41]]
LIGHTS=np.array([[-.48,-.60,.64,.17,.05],[.8,.36,.48,.41,.07]])


def hermite(x):
    t=np.clip(x,0,1)
    return 3*t**2-2*t**3


def oracle(pose,specs,lights):
    # Float64 independent projection. Rotate the incident tangent vector
    # into eye coordinates using the complex conjugate of the eye roll.
    yaw,lift=pose
    result=[]
    for radius,height,roll,view in specs:
        width=np.clip(height,.27,.48)
        offset=Q-np.clip(.46*view,-.29,.29)
        dome=np.maximum(0,width**2-offset**2)**3/width**6
        bump=dome*.22*lift*hermite(abs(yaw)/22)
        wide=np.maximum(0,2*width**2-offset**2)**3/(2*width**2)**3
        contact=wide*.22*lift*hermite(abs(yaw)/22)
        tangent=(lights[:,0]+1j*lights[:,1])*np.exp(-1j*roll)
        ray=.11*radius*tangent/np.maximum(.28,lights[:,2])
        u=Q[:,None]+ray.real
        upper=np.minimum(0,u**2-1)*(1-.21*lift)-ray.imag/height
        result.append(np.column_stack((bump,upper,contact)))
    return np.array(result)


def geometry(exe,tmp,mode):
    errors=[]
    def read(yaw,lift,specs=EYES,lights=LIGHTS):
        pose=[yaw,lift]
        got=arc.curves(exe,tmp,pose,specs,lights,mode)
        ref=oracle(pose,specs,lights)
        # Allow one rounding to the serialized binary32 value.
        np.testing.assert_allclose(got,ref,rtol=6e-8,atol=1e-14)
        errors.append(float(abs(got-ref).max()))
        assert not got[:,[0,-1],0].any()
        for eye,spec in enumerate(specs):
            edge=arc.Rim(got[eye],spec,lights,1.,'borde').edge(Q)
            assert np.all(edge<=0) and not edge[0] and not edge[-1]
        return got

    full=read(31,1)
    assert np.all(full[:,:,0].max(1)>.21)
    assert np.all((full[:,:,3]-full[:,:,0]).max(1)>.05)
    assert not read(0,1)[:,:,0].any() and not read(31,0)[:,:,0].any()
    np.testing.assert_array_equal(read(31,.5)[:,:,0],full[:,:,0]/2)
    np.testing.assert_array_equal(read(22,1),full)
    np.testing.assert_array_equal(read(90,1),full)
    for yaw in (0.,22.):
        # Horizontal tangents on both sides of onset and saturation.
        delta=read(yaw+.01,1)[:,:,0]-read(yaw-.01,1)[:,:,0]
        assert np.max(abs(delta))<2e-7
    mirror=[[r,h,-roll,-v] for r,h,roll,v in EYES]
    reflected=read(-31,1,mirror,LIGHTS*[-1,1,1,1,1])
    np.testing.assert_array_equal(reflected[:,::-1],full)
    swapped=read(31,1,lights=LIGHTS[::-1])
    np.testing.assert_array_equal(swapped,full[:,:,[0,2,1,3]])
    assert np.max(abs(full[:,:,1]-full[:,:,2]))>.15
    read(-11,.84,[[.15,.21,0.,1.],[.94,.52,.22,-1.]])
    resized=read(31,1,[[r*1.4,h,a,v] for r,h,a,v in EYES])
    np.testing.assert_array_equal(resized[:,:,0],full[:,:,0])
    assert np.max(abs(resized[:,:,1:]-full[:,:,1:]))>.03
    # At q=0 light from above extends the shadow down the globe.
    opposite=np.array([[0.,-.6,.8,.3,.05],[0.,.6,.8,.3,.05]])
    flat=[[.5,.35,0.,0.] for _ in range(2)]
    curves=read(31,1,flat,opposite)
    assert curves[0,64,1]>-.79>curves[0,64,2]
    q=np.zeros(1)
    def visibility(power):
        lamps=opposite.copy()
        lamps[:,3]=power
        return arc.Rim(curves[0],flat[0],lamps,1.,'sombra').shade(q,q-.7,q+1)[0]
    assert visibility([.3,0])+.1<visibility([0,.3])<visibility([0,0])==1.
    return full,dict(profiles=len(errors),max_error=max(errors))


def invalid(exe,tmp,mode):
    bad=[(0,0,-90.01),(0,1,-.001),(0,1,1.001),(1,0,0),(1,0,2.001),
         (1,1,0),(1,1,4.001),(1,2,7.1),(1,3,-1.001),
         (2,0,1.01),(2,1,-1.01),(2,2,1.01),(2,3,-.01),(2,4,0),(2,4,1.01)]
    cases=[]
    for part,key,value in bad:
        data=[[31,1],deepcopy(EYES),LIGHTS.tolist()]
        (data[part][len(cases)%2] if part else data[part])[key]=value
        cases.append(data)
    for part in (1,2):
        for count in (1,3):
            data=[[31,1],deepcopy(EYES),LIGHTS.tolist()]
            data[part]=(data[part]*2)[:count]
            cases.append(data)
    for n,data in enumerate(cases):
        folder=tmp/str(n)
        folder.mkdir()
        (folder/'arc.json').write_text(json.dumps(data,allow_nan=False))
        p=subprocess.run([exe,mode,arc.HERE/'arc.nex'],cwd=folder,env=arc.ENV,
                         capture_output=True,timeout=30)
        assert p.returncode>0 and b'assertion failed' in p.stderr and not (folder/'arc.f32').exists(),(data,p)
    return len(cases)


def linear(curve):
    lids=[arc.Rim(curve,EYES[0],LIGHTS,1.,variant) for variant in ('borde','ambos')]
    # Probe upper contact and lower edge. Keep geometry identical when
    # toggling penumbra. Compare reflected increments before gamma or clipping.
    q,b=np.meshgrid(Q[16:-16:4],np.linspace(-1,1,51))
    q,b=q.ravel(),b.ravel()
    n=len(q)
    top=-.79*(1-q*q)
    lower=.45*(1-q*q)+lids[0].edge(q)
    gate=hermite((b-top+.045)/.39)*hermite((lower-b+.045)/.34)*hermite((1-abs(q))/.36)
    old=np.full((n,3),.14)
    film=(np.full(n,.82),np.array([0.,0.,1.]),old,np.ones(n))
    mask=np.ones(n)
    hit=np.tile([0.,0.,0.,0.,1.,1.],(n,1))
    eye=(0.,0.,20.,6.8,.12)
    def sample(lid,coat):
        return tear.transmit(film,old,coat,old*.6,hit,mask,q,b,eye,top,lower,
                             gate,9.4,.5,lid=lid)
    key=np.array([.16,.12,.05])
    fill=np.array([.03,.06,.15])
    result=np.array([[sample(lid,coat) for coat in (key*0,key,fill,key+fill)] for lid in lids])
    assert np.all((0<=result[1])&(result[1]<=result[0]))
    assert (result[0,0]-result[1,0]).max()>.001
    np.testing.assert_array_equal(result[1,:,gate==0],result[0,:,gate==0])
    gloss=result[:,1:]-result[:,:1]
    np.testing.assert_allclose(gloss[0],gloss[1],rtol=0,atol=1e-14)
    np.testing.assert_allclose(gloss[:,2],gloss[:,0]+gloss[:,1],rtol=0,atol=1e-14)
    # Require nonzero gloss on the same samples where contact removed light.
    changed=(result[0,0,:,0]-result[1,0,:,0])>.001
    assert np.all(gloss[1,:2][:,changed].max(axis=(1,2))>.05)
    return dict(samples=n,max_specular_error=float(abs(gloss[1]-gloss[0]).max()),
                contact_samples=int(changed.sum()),diffuse_loss=float((result[0,0]-result[1,0]).max()))


def exit_rays(curve):
    # Keep the original supported arch as a positive control. Loading
    # the broader cheek changes which edge blocks an oblique path.
    free=curve.copy()
    free[:,3]=0
    original=exit_pair(free,-.17)
    assert original[0]>original[1]+.15
    center=exit_pair(curve,-.17)
    left=exit_pair(curve,-.32)
    right=exit_pair(curve,.32)
    assert left[1]>left[0]+.15 and right[0]>right[1]+.15
    return dict(free=original,center=center,left=left,right=right)


def exit_pair(curve,point):
    # Same entry point. The two rays leave the wet surface toward
    # opposite sides of the cheek. Only one sees the lamp unobstructed.
    lid=arc.Rim(curve,EYES[0],LIGHTS,1.,'ambos')
    q=np.full(2,point)
    top=-.79*(1-q*q)
    lower=.45*(1-q*q)+lid.edge(q)
    b=lower-.05
    gate=hermite((lower-b+.045)/.34)
    angle=np.array([-1.2,1.2])
    hit=np.column_stack([q*0,q*0,np.sin(angle/2),q*0,np.cos(angle/2),np.cos(angle/2)])
    old=np.zeros((2,3))
    film=(np.ones(2),np.array([0.,0.,1.]),old,np.zeros(2))
    result=tear.transmit(film,old,np.ones_like(old),old,hit,np.ones(2),q,b,
                         (0.,0.,20.,6.8,.12),top,lower,gate,9.4,lid=lid)
    u=q+(.04+.8*np.maximum(0,.91-np.cos(angle/2)))*9.4*np.tan(angle)/20
    # Independently linearly interpolate the two adjacent lid samples.
    t=(u+1)*64
    i=t.astype(int)
    delta=curve[:,0]-curve[:,3]
    edge=(i+1-t)*delta[i]+(t-i)*delta[i+1]
    expected=np.sqrt(gate)*hermite((.45*(1-u*u)+edge-b+.06)/.17)
    np.testing.assert_allclose(result,np.repeat(expected[:,None],3,axis=1),rtol=0,atol=1e-14)
    return result[:,0].tolist()


def through_shader(curve):
    # Exercise the call from cap.illuminate into the wet film, including
    # a skin tap below the aperture for exposure.
    n=5
    q=np.zeros(4*n)
    grid=((np.zeros(n,int),np.arange(n)),q,np.tile([-.7,-.6,0.,.5,1.3],4),None)
    hit=np.tile([0.,0.,0.,0.,1.,1.],(4*n,1))
    row=np.zeros(55)
    row[14],row[19]=1.,.4
    tile=SimpleNamespace(sample=lambda u,v:(u*0,u*0+1))
    material=(9.4,np.ones(3),tile,(0.,0.))
    old=np.full((n,3),.12)
    film=(np.ones(4*n),np.array([0.,0.,1.]),np.tile(old,(4,1)),np.ones(4*n))
    def sample(lid):
        return cap.illuminate(old,np.zeros((1,n,7)),grid,hit,np.zeros((4*n,3)),
                              (0.,0.,20.,6.8,.12),row,LIGHTS,material,film,rim=lid)
    before=sample(None)
    after=sample(arc.Rim(curve,EYES[0],LIGHTS,1.,'sombra'))
    assert np.all(after[:2]<before[:2])
    np.testing.assert_array_equal(after[2:],before[2:])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve()
    reports={}
    with tempfile.TemporaryDirectory() as root:
        for mode in ('run','interpret'):
            tmp=Path(root)/mode
            tmp.mkdir()
            data,stats=geometry(exe,tmp,mode)
            through_shader(data[0])
            reports[mode]=dict(stats,**linear(data[0]),exit_rays=exit_rays(data[0]),
                               rejected=invalid(exe,tmp,mode))
            if mode=='run':
                first=data.tobytes()
            else:
                assert first==data.tobytes()
    print(json.dumps(reports,separators=(',',':')))
