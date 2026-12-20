"""Read a measured skin transition from authored screen pins, without using the rig."""
import argparse
import json
from pathlib import Path
import numpy as np
from lumen_rgb import read
from lumen_eyes import digest
from lumen_bundle import recipe


def transition(rgb,x,y):
    # Positive red-channel jumps, centred between consecutive pixel rows.
    # Keep both a short and a deeper window to expose edge clipping.
    assert 3<=x<rgb.shape[1]-3 and 2<=y<rgb.shape[0]-4
    window=rgb[y-2:y+5,x-3:x+4,0].astype(float)
    result=[]
    for count in (4,6):
        w=np.maximum(0,np.diff(window[:count+1],axis=0))
        assert w.sum(0).min()>0,'no visible edge'
        trace=(np.arange(count)-1.5)@w/w.sum(0)
        result.append(dict(sag=float(trace[3]-.5*(trace[0]+trace[-1])),
                           center=float(trace.mean()),heights=trace.tolist(),
                           contrast=float(w.sum(0).min())))
    return result


def audit(inputs,pins):
    docs=[]
    for path,variant in zip(inputs,[None,'borde','sombra','ambos'],strict=True):
        d=json.loads((path/'result.json').read_bytes())
        recipe(d,False,variant)
        assert d['version']=='nex-ray-study/1' and d['unet']==0
        docs.append(d)
    ref=docs[0]
    assert all(all(r[k]==ref[k] for k in ('nex','control','performance','night','eyes')) for r in docs)
    checks={}
    for group in zip(*(r['frames'] for r in docs),strict=True):
        tick=group[0]['tick']
        assert tick not in checks
        assert all(all(r[k]==group[0][k] for k in ('tick','role','yaw','measured','correction')) for r in group)
        images=[]
        for f,p in zip(group,inputs,strict=True):
            file=p/f'frame_{tick:03}.png'
            assert digest(file)==f['sha256']
            images.append(read(file))
        origin,lower,upper,both=images
        # Upper light can only attenuate the diffuse term. No colour
        # channel should brighten over the same geometry.
        assert np.all(upper<=origin) and np.all(both<=lower)
        pixels=lambda a,b:int((a!=b).any(-1).sum())
        changes=[pixels(origin,img) for img in images[1:]]
        if not group[0]['yaw']:
            assert not any(changes)
        checks[tick]=dict(different=changes)
        if str(tick) in pins:
            checks[tick]['edges']=[dict(x=x,y=y,control=transition(origin,x,y),
                                         arc=transition(both,x,y)) for x,y in pins[str(tick)]]
    assert all(int(k) in checks for k in pins)
    assert np.all(np.asarray([x['different'] for x in checks.values()]).sum(0)>0)
    return checks


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',type=Path,nargs=4,metavar='DIR',help='same stills from Iris, borde, sombra, ambos')
    p.add_argument('--pins',type=Path,help='optional JSON mapping ticks to zero-based [x,y] pairs')
    a=p.parse_args()
    print(json.dumps(audit(a.studies,json.loads(a.pins.read_text()) if a.pins else {}),allow_nan=False))
