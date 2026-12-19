"""No model files. Validate the silhouette, diffusion constraints, hair, optics and planner."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from portrait_cast import manifest
from recast import constrain, matte, move
from weather import binding, blow, breeze, illuminate, strands


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError(f.__name__+' accepted invalid data')


def main(nex):
    rect = [[80,80],[288,80],[288,304],[80,304]]
    spec = dict(manifest(HERE/'scenes/sol-port.json'),outline=rect,band=16,shift=[0,0])
    field = matte(nex,spec)
    np.testing.assert_array_equal(field,matte(nex,dict(spec,outline=rect[::-1])))
    y,x = np.indices((64,64))*8+4
    dx,dy = np.minimum(x-80,288-x),np.minimum(y-80,304-y)
    sd = np.where(np.minimum(dx,dy)>=0,np.minimum(dx,dy),
                  -np.hypot(np.minimum(dx,0),np.minimum(dy,0)))
    r = np.clip(.5+sd/16,0,1)
    np.testing.assert_allclose(field[...,0],r*r*(3-2*r),rtol=0,atol=3e-8)
    for change in (dict(shift=[0,2]),dict(shift=[-88,0]),dict(shift=[0,True]),
                   dict(outline=rect[:2]),dict(outline=rect+[rect[0]]),dict(band=0),
                   dict(outline=[[0,0],[1,1],[3,3]]),dict(outline=[[0,0],[1,1],[2,float('nan')]])):
        reject(matte,nex,dict(spec,**change))
    rng = np.random.default_rng(82)
    raw,ref,noise = rng.standard_normal((3,64,64,4),dtype=np.float32)
    dest = move(ref,[16,-8])
    assert not dest[-1].any() and not dest[:,:2].any()
    np.testing.assert_array_equal(dest[:-1,2:],ref[1:,:-2])
    for sigma in (4.,1.,0.):
        z = constrain(raw,ref,noise,sigma,field)
        on,off = field[...,0]==1,field[...,0]==0
        np.testing.assert_array_equal(z[on],(ref+noise*sigma)[on])
        np.testing.assert_array_equal(z[off],raw[off])
    print('PASS signed distance, reversed polygon, 8 refusals, offsets and all three noise scales')
    rig,style = (manifest(HERE/f'portraits/sol-{name}.json') for name in ['rig','style'])
    before = copy.deepcopy((rig,style))
    moved = binding(rig,style,[-32,0])
    assert (rig,style)==before and moved['nose'][0]==rig['nose'][0]-32
    for bad in (dict(seed=0),dict(pigment=[1,2,3,4]),dict(eyes=style['eyes'][1:]),
                dict(locks=[dict(style['locks'][0],travel=25)]),
                dict(locks=[dict(style['locks'][0],curve=[[0,16],[0,2]])])):
        reject(binding,rig,dict(style,**bad),[0,0])
    for fps in [16,20,24,30]:
        a,b = (breeze(nex,fps*4+1,fps,w,.4) for w in [1,-1])
        np.testing.assert_array_equal(a,-b)
        assert np.max(abs(a[:,0]))<np.max(abs(a[:,1]))<np.max(abs(a[:,2]))
    wind = strands(nex,161,20,1,style,rig,[0,0])
    f = rng.standard_normal((256,256,4),dtype=np.float32)
    assert np.array_equal(blow(f,wind(0)),f) and np.array_equal(blow(f,wind(160)),f)
    target = blow(f,wind(13))
    assert not np.array_equal(f,target) and np.array_equal(f[110:130,90:135],target[110:130,90:135])
    assert np.array_equal(target,blow(f,wind(13)))
    for k in range(161):
        assert np.max(np.diff(wind(k),axis=1))<.82
    print('PASS damped motion at four rates, fixed face, ordered replay, rig and style validation')
    original = np.full((512,512,3),.18,dtype='f')
    row = np.zeros(10)
    def lit(x):
        return illuminate(original,rig,style,[0,0],row,[x,-.36],True)
    left,right = lit(-.6),lit(.6)
    for x,y,r in style['eyes']:
        area = np.s_[int(y-8):int(y+9),int(x-10):int(x+11),1]
        assert left[area].max()>.58 and left[area].argmax()%21<right[area].argmax()%21
    assert np.all(left[230:]==original[230:]) and np.all(original==.18)
    row[8] = 1
    assert np.array_equal(lit(-.6),original)
    print('PASS directional reflection on two eyes, closed-lid absence and no changes below the face')
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable,'-B',str(HERE/'sequence_cut.py'),'--nex',str(nex.resolve())]
        doc = json.loads(subprocess.check_output(cmd,cwd=tmp))
        assert doc['unet_steps']==78 and not doc['render'] and len(doc['cuts'])==3
        assert sum(c['frames']-1 for c in doc['cuts'])==480
        for args in [['--preview','161'],['--render'],['--night',tmp]]:
            assert subprocess.run([*cmd,*args],cwd=tmp,capture_output=True).returncode
        assert not list(Path(tmp).iterdir())
    print('PASS dry plan, 3 refusals and no output without a render request')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
