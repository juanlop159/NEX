"""Independent NEX field, neural mixture and 2x window tests. No weights."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]
from brief import expand
from consistency import consistent
from inbetween import confidence, mid, read, run
from layers import cubic, mapping, rows
from mosaic import decode, lift, refine, validate, windows
from motion import parse_motion
from render import digest, WEIGHTS


def reject(fn,*args):
    try:
        fn(*args)
    except (ValueError,FileExistsError):
        return
    raise AssertionError('unexpected acceptance')


def preset(key):
    return expand(json.loads((ROOT/f'examples/brief/{key}.json').read_bytes()))


def fields(nex,tmp):
    doc = preset('harbour')
    a = parse_motion(doc)
    field = doc['layers']['fields'][0]
    field.update(box=[0,0,a.width,a.height],move=[16,-4],zoom=0)
    doc['layers']['fields'] = [field]
    def project(t):
        (tmp/'fields.json').write_text(json.dumps(rows(doc)))
        return mapping(nex,tmp,a.width,a.height,t)
    f,m,_ = project(0)
    assert np.all(f==0) and np.all(m==0)
    f,m,p = project(.5)
    assert np.all(f==[-1,.25]) and np.all(m==1) and p['minimum_area']==1
    z = np.indices(f.shape[:2]).sum(0).astype('f')
    np.testing.assert_allclose(cubic(z[...,None],f)[2:-2,2:-2,0],z[2:-2,2:-2]-.75,atol=1e-6)
    field.update(move=[0,0],degrees=12,zoom=7,cycles=1)
    f,_,_ = project(.5)
    y,x = np.indices(f.shape[:2])
    xy = np.stack([x*8+4,y*8+4],-1)-field['pivot']
    rad = np.deg2rad(12)
    c,s = np.cos(rad),np.sin(rad)
    target = (xy@np.array([[c,-s],[s,c]])/1.07-xy)/8
    np.testing.assert_allclose(f,target,atol=1e-6)
    doc['layers']['fields'].append(dict(field,box=[90,90,400,300],degrees=0,zoom=0))
    f,m,_ = project(.10)
    assert not f[24,24].any() and m[0,24,24,0]==0
    for change in [dict(move=[0,False]),dict(zoom=21),dict(wave=float('nan')),
                   dict(pivot=[1,2,3]),dict(box=[0,1,0,2]),dict(cycles=3),dict(feather=7)]:
        invalid = copy.deepcopy(doc)
        invalid['layers']['fields'][0].update(change)
        reject(parse_motion,invalid)
    reject(parse_motion,dict(doc,share=.1))
    reject(parse_motion,dict(doc,joint={}))
    reject(parse_motion,dict(doc,layers=dict(doc['layers'],restart=2)))
    field.update(zoom=0,degrees=0,cycles=0,move=[96,0],box=[30,0,a.width,a.height],feather=12)
    reject(project,1)


def mixture(nex,tmp):
    rng = np.random.default_rng(333)
    features = rng.uniform(0,12,(8,8,10)).astype('f')
    got = confidence(nex,tmp,features)
    w,b,v,c = map(np.array,json.loads((HERE/'fusion.json').read_bytes()))
    h = np.maximum(0,features@w.reshape(12,10).T+b)
    logits = h@v.reshape(3,12).T+c
    scores = np.exp(logits-logits.max(axis=2,keepdims=True))
    np.testing.assert_allclose(got,scores/scores.sum(axis=2,keepdims=True),atol=5e-7)
    reject(confidence,nex,tmp,features*100)
    reject(confidence,nex,tmp,features*np.nan)
    a = rng.integers(0,256,(64,128,3),dtype='uint8')
    assert np.array_equal(a,mid(nex,tmp,a,a)[0])
    right = np.roll(a,4,axis=1)
    u = mid(nex,tmp,a,right)[0]
    v = mid(nex,tmp,right,a)[0]
    assert np.array_equal(u,v)
    y,x = np.indices((128,128))
    def disk(x0):
        return np.repeat(np.where((x-x0)**2+(y-66)**2<27**2,225,20).astype('uint8')[...,None],3,2)
    a,b,expected = disk(58),disk(70),disk(64)
    result,_,planes = mid(nex,tmp,a,b)
    assert np.abs(result.astype('f')-expected).mean()<np.abs(planes[...,0]-expected).mean()


def mosaic(nex,tmp):
    job = preset('helmet')
    validate(job,11)
    reject(validate,job,1)
    reject(validate,dict(job,width=640,height=576),11)
    reject(validate,expand(dict(image='portrait')),12)
    w,h = 320,256
    y,x = np.indices((h//8,w//8))
    z = np.stack([x,y,x+y,2*x-y],-1).astype('<f4')
    z.tofile(tmp/'base.f32')
    out,ramp = lift(nex,tmp,w,h,93,1e-9)
    v,u = np.indices((h//4,w//4))*.5-.25
    expected = np.stack([u,v,u+v,2*u-v],-1)
    np.testing.assert_allclose(out[0,4:-4,4:-4],expected[4:-4,4:-4],atol=1e-6)
    tiles = list(windows(w,h,ramp))
    mass = np.zeros_like(out)
    for rect,mask in tiles:
        mass[rect] += mask
    np.testing.assert_allclose(mass,1,atol=1e-7)
    class Fake:
        times = [1,0]
        grid = [1,.5]
        def predict(self,z,i,t):
            return z*0+1
        def step(self,i,x,eps,prev):
            return x+eps+prev,x*0+1
        def decode(self,x):
            return np.ones((1,x.shape[1]*8,x.shape[2]*8,3),'f')*.25
    obj = Fake()
    got = refine(obj,obj,out,tiles,0)
    np.testing.assert_allclose(got,out+4,atol=1e-5)
    assert np.all(decode(obj,got,tiles)==64)


def color(nex,tmp):
    rng = np.random.default_rng(945)
    for kind in ('random','saturated','solid'):
        base = rng.integers(0,256,(73,91,3),dtype='uint8')
        raw = rng.integers(0,256,(146,182,3),dtype='uint8')
        if kind=='saturated':
            base = np.where(base<128,0,255).astype('uint8')
        elif kind=='solid':
            base.fill(190)
            raw.fill(250)
        out,metrics = consistent(base,raw)
        assert metrics['maximum_luma_transfer']<=10
        assert np.array_equal(out.reshape(73,2,91,2,3).sum(axis=(1,3)),4*base.astype('i'))
        if kind=='solid':
            assert np.all(out==190)
    reject(consistent,base,base)


def archive(nex,tmp):
    folder = tmp/'source'
    folder.mkdir()
    doc = dict(version='nex-motion/1',job=dict(preset('turn'),width=128,height=64,frames=2),weights=WEIGHTS,frames=[])
    for i in range(2):
        path = folder/f'frame_{i:03d}.png'
        Image.new('RGB',(128,64),color=(40,60,160+i*10)).save(path)
        doc['frames'].append(dict(file=path.name,sha256=digest(path)))
    (folder/'receipt.json').write_text(json.dumps(doc))
    dst = tmp/'result'
    run(nex,folder,dst)
    receipt = json.loads((dst/'receipt.json').read_bytes())
    assert len(receipt['frames'])==3 and receipt['fps']==2*doc['job']['fps']
    assert receipt['movie_sha256']==digest(dst/'motion.avi')
    for i,item in enumerate(doc['frames']):
        assert item['sha256']==digest(dst/f'frame_{i*2:03d}.png')
    reject(run,nex,folder,dst)
    reject(read,dst)
    (folder/'frame_001.png').write_bytes(b'changed')
    reject(read,folder)
    for option,key in [('--inbetween','helmet'),('--mosaic','nectar')]:
        args = [option]+(['11'] if option=='--mosaic' else [])
        test = subprocess.run([sys.executable,'-B',str(ROOT/'tools/brief.py'),'--render',
              '--request',str(ROOT/f'examples/brief/{key}.json'),'--out',str(tmp/'no'),
              '--nex',str(nex),'--backend','cpu','--weights',str(tmp),*args],capture_output=True)
        assert test.returncode==2 and option.encode() in test.stderr and not (tmp/'no').exists()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE'] = '1'
    nex = Path(sys.argv[1]).resolve()
    for fn in (fields,mixture,mosaic,color,archive):
        with tempfile.TemporaryDirectory() as t:
            fn(nex,Path(t))
        print('PASS',fn.__name__)
