"""Geometry, MLP arithmetic, occlusion, checkpoint and eyelid checks. No SD weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
sys.path.insert(0,str(HERE))
from blink import timing
from depth_keys import read_spec,schedule,seal,validate_prefix
from depth_take import Sequence,compose,foreground,framing,matte
from eyepose import read
from latent_mix import candidates,predict
from parallax import alignment,inverse,plan,validate
from render import digest


def reject(fn,*args):
    try:
        fn(*args)
    except (ValueError,FileNotFoundError):
        return
    raise AssertionError(f'{fn.__name__} allowed invalid input')


def camera(nex,tmp):
    for name,cap,top in [('iris',132,32),('sienna',108,8),('iris-cpu',44,32)]:
        spec = read_spec(HERE/f'shots/{name}.json')
        assert validate(spec)==cap
        rows = plan(nex,spec)
        assert rows[0]['yaw']==rows[0]['nod']==rows[0]['breath']==0
        assert rows[-1]['x']==spec['camera'][1] and rows[-1]['z']==spec['camera'][2]
        f,rail,push,mid,far = spec['camera']
        near,start,*_ = spec['object']
        errors = []
        for i,r in enumerate(rows):
            t = i/(len(rows)-1)
            q = t**3*(10-15*t+6*t*t)
            assert abs(r['x']-rail*q)<1e-9
            pan = f*r['x']/(mid-r['z'])
            expected = f*(near*start/f-r['x'])/(near-r['z'])+pan
            assert abs(r['near_x']-expected)<1e-8 and abs(r['far_x']-pan+f*r['x']/(far-r['z']))<1e-8
            assert r['near_scale']>=r['face_scale']>=r['far_scale']
            flow,mask,proof = inverse(r,spec)
            x,y = alignment(r,flow,spec)
            v,u = np.indices(x.shape)
            errors.append(np.hypot(u-x,v-y).max())
            assert proof['min_area']>.15 and 0<=mask.min()<=mask.max()<=1
        assert max(errors)<.02/8
        keys = {t:np.zeros((64,64,4),dtype='f') for _,t,_ in schedule(spec)[1:]}
        seq = Sequence(spec,rows,keys)
        assert framing(seq)==top and seq.latent(0,nex) is keys[0]
        assert np.count_nonzero(seq.latent(1,nex))==0
    for key,value in [('seconds',13),('fps',True),('stride',3),('guide',float('nan')),
                      ('object',[1700,0,5,80,1,3]),('face',[264,209,168,20])]:
        reject(validate,dict(spec,**{key:value}))
    reject(inverse,dict(rows[-1],pan=400),spec)
    (tmp/'bad.json').write_text('{"fps":12,"fps":12}')
    reject(read_spec,tmp/'bad.json')
    args = [sys.executable,'-B',str(HERE/'shot.py'),'--shot','iris','--nex',str(nex)]
    assert json.loads(subprocess.check_output(args))['predicted']==96
    (tmp/'bad.json').write_text('{"camera":[]}')
    assert subprocess.run([*args,'--stage',str(tmp/'bad.json')],capture_output=True).returncode==2


def network(nex,tmp):
    x = np.random.default_rng(23).uniform(0,4,(32,32,10)).astype('f')
    a,b,c,d = map(np.array,json.loads((HERE/'latent_mix.json').read_bytes()))
    h = np.maximum(0,x@a.reshape(12,10).T+b)
    raw = h@c.reshape(3,12).T+d
    ref = np.exp(raw-raw.max(-1,keepdims=True))
    ref /= ref.sum(-1,keepdims=True)
    np.testing.assert_allclose(predict(nex,x),ref,atol=1e-7,rtol=1e-7)
    reject(predict,nex,x-12)
    spec = read_spec(HERE/'shots/iris-cpu.json')
    keys = {k:np.full((64,64,4),k,dtype='f') for k in (0,4,8,12,16)}
    seq = Sequence(spec,plan(nex,spec),keys)
    x,z = candidates(seq,4,0,8)
    seq.residuals[4].fill(100)
    x2,z2 = candidates(seq,4,0,8)
    assert np.array_equal(x,x2) and np.array_equal(z,z2)
    np.testing.assert_allclose(z,4,atol=3e-6,rtol=0)
    reject(candidates,seq,4,4,8)


def occlusion(nex,tmp):
    spec = read_spec(HERE/'shots/sienna.json')
    prop = np.zeros((512,512,3),'f')
    reject(matte,prop,spec)
    prop[15:492,50:]=1
    layer = matte(prop,spec)
    row = plan(nex,spec)[0]
    rgba = foreground(layer,spec,row,8)
    assert rgba[:,:30,3].max()>.9 and rgba[:,-90:,3].max()==0
    face = np.full((448,448,3),.37,'f')
    assert np.array_equal(compose(face,rgba)[:,-90:],face[:,-90:])
    assert np.count_nonzero(foreground(layer,spec,dict(row,near_x=950)))==0
    assert rgba.min()>=0 and rgba.max()<=1


def checkpoint(nex,tmp):
    spec = read_spec(HERE/'shots/iris-cpu.json')
    identity = dict(job=spec,runtime='fixture')
    data = dict(identity=identity,records=[])
    for name,tick,calls in schedule(spec):
        file = tmp/(name+'.f32')
        seal(file,bytes(65536))
        data['records'].append(dict(file=file.name,tick=tick,calls=calls,sha256=digest(file)))
    validate_prefix(tmp,data,identity,True)
    reject(validate_prefix,tmp,data,dict(identity,runtime='other'),True)
    last = data['records'].pop()
    validate_prefix(tmp,data,identity)
    reject(validate_prefix,tmp,data,identity,True)
    data['records'].append(dict(last,tick=0))
    reject(validate_prefix,tmp,data,identity,True)
    data['records'][-1] = last
    seal(file,b'!'+bytes(65535))
    reject(validate_prefix,tmp,data,identity,True)
    seal(file,np.full(16384,float('nan'),dtype='<f4').tobytes())
    last['sha256'] = digest(file)
    reject(validate_prefix,tmp,data,identity,True)
    file.unlink()
    reject(validate_prefix,tmp,data,identity,True)


def lids(nex,tmp):
    spec = read(HERE/'stages/blink.json')
    a = timing(nex,129,16,spec['peaks'])
    assert np.flatnonzero(a==1).tolist()==spec['peaks'] and np.count_nonzero(a)==10
    assert a[26]<a[28] and a[27]>a[28]>a[29]>a[30]>0
    reject(timing,nex,129,8,[27])
    reject(timing,nex,129,16,[127])
    (tmp/'bad.json').write_text(json.dumps(dict(spec,peaks=[12,13])))
    reject(read,tmp/'bad.json')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    for fn in (camera,network,occlusion,checkpoint,lids):
        with tempfile.TemporaryDirectory() as tmp:
            fn(Path(sys.argv[1]).resolve(),Path(tmp))
        print('PASS',fn.__name__)
