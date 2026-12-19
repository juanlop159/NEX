"""No model files required. Run with the target NEX executable."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
sys.path.insert(0,str(HERE))
from attention import score
from nocturne import Head, corneas, full, light_frame, lighting
from weather import binding


def read(path):
    return json.loads((HERE/path).read_text())


def check(nex):
    spec = read('performances/passage.json')
    rows = score(nex,spec)
    signals = lighting(nex,rows,20,1,2.5)
    other = lighting(nex,rows,20,-1,2.5)
    assert signals.shape==(281,5)
    assert np.array_equal(signals[:,0],-other[:,0])
    assert np.array_equal(signals[:,1:],other[:,1:])
    assert np.array_equal(signals[0],signals[-1])
    assert np.max(abs(signals[:,4]-rows[:,7]*2.5))<.0001
    peak = int(signals[:,2].argmax())
    trough = int(signals[:,3].argmin())
    assert 3<=trough-peak<=15 and .30<=signals[trough,3]<.33
    assert signals[180,3]<signals[230,3]<.53
    assert not lighting(nex,rows,20,1,0)[:,4].any()
    for name in ['sol','iris','cedar']:
        style = read(f'portraits/{name}-style.json')
        rig = binding(read(f'portraits/{name}-rig.json'),style,[0,0])
        head = Head(rig)
        uv,normals,step = head.project(0.)
        assert step==1 and np.array_equal(uv[...,0],head.x)
        assert np.max(abs(np.linalg.norm(normals,axis=-1)-1))<1e-5
        for yaw in [-20.,-14.,19.,20.]:
            uv,normals,step = head.project(yaw)
            assert step>.12 and np.all(np.diff(uv[...,0],axis=1)>0)
            assert np.array_equal(uv[...,1],head.y)
            assert np.max(abs(uv[:,[0,-1],0]-head.x[:,[0,-1]]))<1e-5
        head.depth[:,90] = 4096.
        try:
            head.project(19.)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted fold')
        head = Head(rig)
        uv,normals,step = head.project(0.)
        base = np.full((512,512,3),.61,dtype='f')
        a,b = (light_frame(base,head,uv,normals,s[0]) for s in [signals,other])
        assert np.isfinite(a).all() and np.mean(abs(a-b))>.001
        for k in spec['blinks']:
            tmp = a.copy()
            assert not corneas(tmp,uv,rig,style,[0,0],rows[k],signals[k])
            assert np.array_equal(tmp,a)
        tmp = a.copy()
        stats = corneas(tmp,uv,rig,style,[0,0],rows[0],signals[0])
        assert len(stats)==2 and np.isfinite(tmp).all()
        ox,oy = full(uv).transpose(2,0,1)
        safe = np.ones_like(ox,dtype=bool)
        for x,y,r,*_ in rig['eyes']:
            inside = (abs(ox-x)<1.3*r)&(abs(oy-y)<1.2*r)
            assert np.max(abs(tmp[inside]-a[inside]))>.01
            safe &= ~inside
        assert np.array_equal(tmp[safe],a[safe])
    cmd = [sys.executable,str(HERE/'nocturne_take.py'),'--nex',str(nex)]
    plan = json.loads(subprocess.check_output(cmd))
    assert plan['frames']==281 and not plan['render']
    for args in (['--preview','281'],['--wind','nan'],['--turn','2.51'],['--render']):
        p = subprocess.run(cmd+args,capture_output=True)
        assert p.returncode and b'ValueError' in p.stderr
    studio = [sys.executable,str(HERE/'nocturne_studio.py'),'--nex',str(nex)]
    plan = json.loads(subprocess.check_output(studio))
    assert plan['pending']=={'actor':20,'pose':18,'scene':20} and plan['unet_steps']==58
    assert json.loads(subprocess.check_output(studio+['--preview','2','3','2']))['frames']==2
    for args in (['--preview','-1'],['--render'],['--scene','absent']):
        p = subprocess.run(studio+args,capture_output=True)
        assert p.returncode and b'ValueError' in p.stderr
    print('PASS NEX light, delay, projection, folds, lids, locality, three crops, CLI')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    check(Path(sys.argv[1]).resolve())
