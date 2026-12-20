"""Independent projection, lighting and input checks for the two-eye reflector."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from acting_movie import ROOT
from bounce import Bounce,solve
from gesture import gaze


def reference(boxes,rows):
    # In the neutral face plane rotate the signed offsets as complex numbers.
    # An oblique view foreshortens the iris but does not change the lever arm.
    yaw,az,el=np.radians(rows[:,:3].T)
    width,roll,radius=boxes[:,:3].T
    offset=1.14*np.outer(np.sin(az)+1j*np.sin(el),width*np.exp(1j*roll))
    radii=np.column_stack((np.cos(az),np.cos(el)))[:,None,:]*radius[None,:,None]

    # Rotate incoming rays back into actor space, leaving the normals fixed.
    basis=np.zeros((len(rows),3,3))
    basis[:,0,0]=basis[:,2,2]=np.cos(yaw)
    basis[:,1,1]=1
    basis[:,0,2]=np.sin(yaw)
    basis[:,2,0]=-np.sin(yaw)
    rays=np.empty_like(basis)
    rays[:,0,:2]=rows[:,3:5]
    rays[:,0,2]=.87
    rays[:,1]=[-1.63,-.66,.54]
    rays[:,2]=[0,0,1]
    rays/=np.linalg.norm(rays,axis=2,keepdims=True)
    key,fill,front=np.maximum(0,rays@basis@boxes[:,3:].T).transpose(1,0,2)
    energy=key*(.53+.56*rows[:,5:6])+.84*(.52*fill+.25*fill**4)
    s=np.clip((.445-energy)/.36,0,1)
    shade=3*s**2-2*s**3
    rgb=rows[:,6:]
    room=rgb@np.array([.2126,.7152,.0722])
    tint=np.minimum(1.2,1+.25*(rgb-room[:,None])/(room[:,None]+.01))
    board=tint*(.96*room/(room+.024))[:,None]
    gain=np.minimum(.95,(front*shade)[:,:,None]*board[:,None,:])
    return np.concatenate([offset.real[...,None],offset.imag[...,None],radii,gain],axis=2)


def fixture(exe):
    # Two different rolls and iris sizes with known constant orbital normals.
    y,x=np.mgrid[1:101:2,1:201:2]
    normals=np.array([[-.3,0,np.sqrt(.91)],[.4,0,np.sqrt(.84)]])
    head=SimpleNamespace(x=x,y=y,normal=normals[(x>=100).astype(int)])
    eyes=[[50,50,22,8,.12],[150,50,18,7,-.09]]
    centres=[[50,50,9],[150,50,8]]
    boxes=np.column_stack((np.array(eyes)[:,[2,4]],np.array(centres)[:,2],normals))
    rows=np.random.default_rng(248).uniform([-20,-30,-20,-1.4,-.5,0,0,0,0],
                                             [20,30,20,1.4,.5,1,1,1,1],(280,9))
    rows[0]=[15,6.9,2,-1.2,-.45,.12,.06,.08,.11]
    rows[1]=rows[0]*[1,-1,-1,1,1,1,1,1,1]
    controls=np.zeros((2,9))
    controls[:,:2]=rows[:2,1:3]
    boxes_view=dict(eyes=eyes)
    style=dict(eyes=centres)
    for i,delta in enumerate((6.6,-6.6)):
        rows[i,1:3]=gaze(controls[i],delta,boxes_view,style)[:2]
    np.testing.assert_allclose(rows[:2,1],[13.5,-13.5],rtol=0,atol=1e-12)
    rows[2:6]=[0,0,0,-1.4,.5,0,0,0,0]
    rows[3,6:]=.1
    rows[4,6:]=1
    rows[5,6:]=[1,.5,.25]
    rows[6]=[0,0,0,0,0,1,1,1,1]
    rows[7]=[20,-30,20,1.4,-.5,1,0,0,1]
    rows[8:169]=rows[0]
    rows[8:169,0]=np.linspace(-20,20,161)
    # Reconstruct the host's input contract, including degree-zero RGB.
    coeff=np.zeros((len(rows),3,10))
    coeff[:,:,0]=rows[:,6:]*3/32
    view=SimpleNamespace(exe=exe,n=len(rows),model=SimpleNamespace(head=head),
                         eyes=eyes,doc=dict(iris=dict(centres=centres)),turns=rows[:,0],
                         poses=rows[:,1:3],signals=rows[:,3:6],ambient=SimpleNamespace(coeff=coeff))
    return boxes,rows,Bounce(view).rays


def invalid(exe,boxes,row):
    a,b=boxes.tolist()
    valid=[row.tolist()]
    bad=[[],[[]],[[a],valid],[[a,b],[]],[[a,b],valid*281],
         [[a,b[:-1]],valid],[[a,b],[valid[0][:-1]]]]
    for i,value in [(0,3.99),(0,81),(1,-1.01),(2,.99),(2,b[0]),(3,0),(5,-b[5])]:
        altered=b.copy()
        altered[i]=value
        bad.append([[a,altered],valid])
    for i,value in enumerate([-20.1,31,-21,1.41,-.51,1.01,-.01,1.01,-.01]):
        altered=valid[0].copy()
        altered[i]=value
        bad.append([[a,b],[altered]])
    with tempfile.TemporaryDirectory() as td:
        for data in bad:
            (Path(td)/'bounce.json').write_text(json.dumps(data))
            for mode in ('run','interpret'):
                p=subprocess.run([exe,mode,ROOT/'tools/acting/bounce.nex'],cwd=td,
                                 capture_output=True,timeout=30)
                assert p.returncode and not p.stdout,(mode,data)
    return len(bad)


def test(exe):
    boxes,rows,host=fixture(exe)
    vm=solve(exe,boxes.tolist(),rows.tolist())
    interp=solve(exe,boxes.tolist(),rows.tolist(),'interpret')
    np.testing.assert_array_equal(vm,interp)
    expected=reference(boxes,rows)
    error=max(float(np.abs(a-expected).max()) for a in (vm,host))
    assert error<1e-12,error
    np.testing.assert_allclose(vm[0,:,:2],-vm[1,:,:2],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(vm[0,:,2:],vm[1,:,2:])
    wrong=boxes.copy()
    wrong[:,0]=boxes[:,2]
    legacy=rows[:2].copy()
    legacy[:,1]=[6.9,-6.9]
    def miss(params,poses):
        delta=reference(params,poses)[:,:,:2]-vm[:2,:,:2]
        return float(np.linalg.norm(delta,axis=2).min())
    radius_error=miss(wrong,rows[:2])
    gaze_error=miss(boxes,legacy)
    assert radius_error>2 and gaze_error>2
    gain=vm[:,:,4:]
    assert not gain[2].any() and not gain[6].any()
    assert np.all(gain[4,1]>gain[3,1]) and np.all(gain[3,1]>0)
    assert np.ptp(gain[4,1])==0 and gain[5,1,0]==.95>gain[5,1,1]>gain[5,1,2]
    # The maximum slope of smoothstep is 1.5. Both incidence cosines
    # and the forward projection are 1-Lipschitz in yaw (radians).
    slope=.96*1.2*(1+1.5*(1.09+.84*(.52+1))/.36)
    sweep=gain[8:169]
    step=float(np.abs(np.diff(sweep,axis=0)).max())
    assert 0<step<=slope*np.radians(.25) and np.ptp(sweep[:,1,1])>.3
    bad=invalid(exe,boxes,rows[0])
    print(json.dumps(dict(engines=2,frames=len(rows),eyes=2*len(rows),max_error=error,
                          radius_error_px=radius_error,gaze_error_px=gaze_error,
                          peak_gain_step=step,refused_per_engine=bad)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    test(parser.parse_args().nex.resolve())
