"""Independent controls for the NEX expression experiment. No model files."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from depth_take import Sequence
from expression import Performance,area,specification
from expression_keys import check
from expression_take import corrected,pose
from parallax import plan
from perform import compile_line
from render import digest


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f'accepted invalid input to {fn.__name__}')


def directions(nex):
    for actor,late,short in [('Iris',True,False),('Sienna',False,False),('Iris',False,True)]:
        en = actor+' smiles at the '+('end' if late else 'beginning')
        es = actor+' sonríe al '+('final' if late else 'inicio')
        task = compile_line(nex,es,short)
        assert task==compile_line(nex,en,short)==compile_line(nex,actor+'  SONRIE.',short)
        name,shot,s,n = task
        assert s==specification(HERE/'expressions'/(name+'.json'),shot)[0]
        assert n==shot['fps']*shot['seconds']+1
        other = compile_line(nex,actor+' smiles slightly at the '+('beginning' if late else 'end'),short)
        es2 = actor+' sonri\u0301e levemente al '+('inicio' if late else 'final')
        assert other==compile_line(nex,es2,short)
        t = other[2]
        assert (t['ticks'][0]==0)==late and (t['ticks'][-1]==n-1)!=late
        assert math.isclose(t['lift'],s['lift']*.6) and math.isclose(t['spread'],s['spread']*.6)
        assert other[1]==shot and t['prompt']==s['prompt']
    for line in ['Iris smiles and','Iris sonríe y y','Iris smiles at the end again',
                 'Iris sonríe al inicio al final','Sienna smiles levemente','Sienna smiles\n',
                 'Iris sonrie fuerte','Morgan sonríe','Iris smiles at','Iris smiles.'+'.',
                 'Sienna smiles'+' '*129,'iris','']:
        reject(compile_line,nex,line)
    reject(compile_line,nex,'Sienna smiles',True)
    print('PASS ES/EN, 3 timelines, defaults, intensity and 14 unsupported directions')


def field(nex):
    _,shot,s,n = compile_line(nex,'Iris smiles',True)
    z = np.random.default_rng(211).normal(size=(64,64,4)).astype('f')
    seq = Sequence(shot,plan(nex,shot),{0:z})
    p = Performance(seq,nex,s)
    assert p.keys==[2,4,6] and p.active==list(range(1,8)) and n==17
    assert .15<p.minimum<=1 and 0<p.peak<30
    assert not p.controls[[0,*range(8,n)]].any()
    l,r,c = p.controls[2]
    assert l==.5 and 0<c<r<l and p.controls[4,0]==p.controls[4,1]==1
    f = p.field
    np.testing.assert_allclose(f[16,30,:2],
        [-s['spread']*math.exp(-.0092),s['lift']*(.17+.83/1.32)],rtol=2e-7,atol=0)
    assert not f[[0,-1],:,-1].any() and not f[:,[0,-1],-1].any()
    np.testing.assert_array_equal(f[...,0],-f[:,::-1,0])
    np.testing.assert_array_equal(f[...,1:3],f[:,::-1,1:3])
    assert 0<f[16,20,1]<f[16,30,1] and f[16,20,0]==0
    invert = np.zeros((3,3,2),'f')
    invert[:,1,0]=-2
    assert area(invert)<0
    updates = {k:np.full_like(z,.33) for k in p.keys}
    for k in (3,4):
        mask = p.maps[k][1][...,0]
        plain,learned = (pose(p,k,z,options) for options in ({},updates))
        assert np.any(learned!=plain) and np.any(plain!=z)
        for candidate in (plain,learned):
            np.testing.assert_array_equal(candidate[mask==0],z[mask==0])
    x = np.full((2,2,3),120,'uint8')
    matte = np.array([[255,0],[128,0]],'uint8')
    result = corrected(x,x,x+40,matte,np.array([[1,0],[1,1]],'f'))
    assert (result[0]==120).all() and (result[1,1]==160).all()
    assert (result[1,0]==round(math.sqrt(120**2+(160**2-120**2)*127/255))).all()
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'expression.json'
        for bad in [dict(ticks=[0,4,4,9]),dict(ticks=[0,4,4,18]),dict(steps=True),
                    dict(lift=float('nan')),dict(lips=[10,10,70]),dict(ignore=0)]:
            file.write_text(json.dumps(dict(s,**bad)))
            reject(specification,file,shot)
    print('PASS support, symmetry, delayed cheeks, interpolation, fold, opacity and spec guards')


def boundary():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        f = root/'mouth_002.f32'
        f.write_bytes(bytes(65536))
        row = dict(tick=2,file=f.name,sha256=digest(f))
        doc = dict(identity={'keys':'A'},frames=[row])
        check(root,doc,doc['identity'],[2,4,6],False)
        check(root,doc,doc['identity'],[2],True)
        reject(check,root,doc,doc['identity'],[2,4,6],True)
        reject(check,root,doc,doc['identity'],[4],True)
        reject(check,root,doc,{'keys':'B'},[2],True)
        f.write_bytes(bytes(65535)+b'1')
        reject(check,root,doc,doc['identity'],[2],True)
        f.write_bytes(np.full(16384,np.nan,'<f4').tobytes())
        row['sha256'] = digest(f)
        reject(check,root,doc,doc['identity'],[2],True)
    print('PASS partial and complete recovery, wrong shot, wrong tick, corruption, nonfinite')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    directions(Path(sys.argv[1]))
    field(Path(sys.argv[1]))
    boundary()
