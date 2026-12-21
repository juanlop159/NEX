"""Compare identical banks across Penumbra and Faceta. No learned detector scores."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from neural_faceta_session import call, sha


def read(path):
    return json.loads(path.read_bytes())


def compare(control, session):
    src,dst=control/'take',session/'take'
    a,b=read(src/'take.json'),read(dst/'take.json')
    assert 'penumbra' not in a and a['detail'] and b['detail']
    assert len(a['records'])==len(b['records'])==80
    for key in ('backend','bank','eye','lids','yaw','cue','control','nex','wav'):
        assert a[key]==b[key],key
    assert a['wav']==sha(src/'mix.wav')==sha(dst/'mix.wav')==sha(session/'night/mix.wav')
    changed=[]
    for i,(p,q) in enumerate(zip(a['records'],b['records'])):
        for k in ('event','tick','projection','keys','sample','flow','hidden','weight','support'):
            assert p[k]==q[k],(i,k)
        f=f'frame_{i:03}.png'
        assert p['png']==sha(src/f) and q['png']==sha(dst/f)
        if p['png']!=q['png']:
            changed.append(i)
            assert q['event'][2]>0, i
            aa,bb=(np.asarray(Image.open(p/f)) for p in (src,dst))
            y,x=np.where((aa!=bb).any(axis=2))
            # This includes the decoder's receptive field around both eyes.
            cx,cy,d=b['eye']
            assert x.size and np.max(abs(y-cy))<d*.8 and np.max(abs(x-cx))<d*1.6
        else:
            assert p['features']==q['features'],i
    if not any(row[3] for row in b['penumbra']):
        assert not changed
    return dict(changed=changed,unchanged=80-len(changed),wav=a['wav'])


def direction(session,bank,exe):
    raw=session/'take'
    take=read(raw/'take.json')
    night=session/'night'
    data=read(night/'light.json')
    assert 'panel' in data
    side=data['side']
    cx,cy,d=take['eye']
    names=[0,take['cue']+6,take['cue']+35,79]
    with tempfile.TemporaryDirectory(prefix='penumbra-key-') as w:
        tmp=Path(w)
        reverse=tmp/'opposite'
        call(['faro',raw,'-p','--rim',bank,'-s',str(-side),'-f',','.join(map(str,names)),
              '-o',reverse],exe,tmp)
        assert read(reverse/'light.json')['panel']==data['panel']
        rows=[]
        for frame in names:
            f=f'frame_{frame:03}.png'
            delta=[]
            for sign in (-1,1):
                x=round(cx+sign*.59*d)
                y=round(cy+.38*d)
                def patch(folder):
                    with Image.open(folder/f) as im:
                        return float(np.asarray(im.convert('L'))[y-6:y+7,x-6:x+7].mean())
                delta.append(patch(night)-patch(reverse))
            # Inverting the panel must change the cheek on the requested side.
            assert all(s*side*diff>0 for s,diff in zip((-1,1),delta)),(frame,delta)
            rows.append(dict(tick=frame,chosen_minus_opposite=delta))
    return dict(side=side,measurements=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('session',type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--control',type=Path)
    a=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    session=a.session.resolve()
    bank=a.bank.resolve() if a.bank else session/'take'
    result=dict(light=direction(session,bank,a.nex.resolve()))
    if a.control:
        result['action']=compare(a.control.resolve(),session)
    print(json.dumps(result,allow_nan=False))
