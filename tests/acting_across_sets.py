"""Compare one fixed performance in two different sets, both square and wide."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acting_movie import read,sha
from acting_wide_identity import pixels,projected
from performance import compile_take,fingerprint,identity,matte,rigged_head
from transport import Volume,response
from nocturne import full


def verify(exe,first,second):
    sets=[]
    for night,take,wide in (first,second):
        src,_,face,_,scene,target=identity(SimpleNamespace(nex=exe,source=night))
        movie=read(take/'result.json')
        view=read(wide/'result.json')
        assert movie['version']=='nex-directed/1' and not movie['preview']
        assert view['version']=='nex-panorama/1' and not view['preview']
        assert view['request']['film']==sha(take/'result.json')
        assert view['request']['source']==movie['source']==sha(night/'result.json')
        assert view['request']['programs']['renderer']==movie['programs']==fingerprint(exe)
        assert view['request']['camera']==view['camera']
        assert movie['volume'] and movie['iris'] and movie['eyelid'] and movie['reflections']
        actor=night/'assets/actor/subject.png'
        sets.append((movie,view,sha(actor),sha(night/'assets/scene/scene.png')))
    a,b=sets
    assert a[2]==b[2] and a[3]!=b[3], 'expected one actor in two different sets'
    for key in ('volume','iris','plan','backend','side','rain','cue'):
        assert a[0][key]==b[0][key],key
    plan,_,controls,signals,_=compile_take(exe,movie['plan']['line'],src['side'],src['seed'],src['rain'])
    assert plan==movie['plan'] and plan['frames'] in (160,280)
    n=plan['frames']
    assert all(len(doc['frames'])==n for s in sets for doc in s[:2])
    head,protect=rigged_head(face['rig'],matte(exe,scene))
    model=Volume(head,protect,actor)
    yaw=signals[:,4]
    lag=response(exe,yaw)
    eyes=movie['iris']['apertures']
    x,y=(np.array(eyes[0][:2])+eyes[1][:2])/2
    totals=np.zeros(4,np.int64)
    for k in range(n):
        uv,_,_=model.project(yaw[k],lag[k])
        assert hashlib.sha256(uv.tobytes()).hexdigest()==movie['volume']['maps'][str(k)]
        lookup=full(uv)
        masks=list(projected(lookup,eyes,target[2]['mouth']))
        # Deliberately fixed inspection area in neutral portrait pixels.
        masks.append(((lookup[...,0]-x)/90)**2+((lookup[...,1]-y-25)/104)**2<1)
        rows=[]
        for (_,take,wide),(original,view,_,_) in zip((first,second),sets,strict=True):
            f,g=original['frames'][k],view['frames'][k]
            assert f['tick']==g['tick']==k and g['input']==f['sha256']
            assert f['signal']==signals[k].tolist() and f['controls']==controls[k].tolist()
            square=pixels(take,f,(512,512))
            screen=pixels(wide,g,(896,504))
            shift=view['camera']['x']
            assert type(shift) is int and -64<=shift<=448
            rows.append((square,screen,shift))
        for j,mask in enumerate(masks):
            reference=rows[0][0][mask]
            assert len(reference)>0
            for square,screen,shift in rows:
                lo,hi=max(0,-shift),min(512,896-shift)
                visible=mask[:504,lo:hi]
                assert visible.sum()==len(reference),('cropped face',k,j)
                assert np.array_equal(reference,square[mask]),('different performance',k,j)
                assert np.array_equal(reference,screen[:,lo+shift:hi+shift][visible]),('changed face',k,j)
            totals[j]+=len(reference)
    return dict(matched=totals.tolist(),frames=n,actor=a[2],different_plate=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    for arg in ('first','second'):
        parser.add_argument(arg,nargs=3,type=Path,help='NIGHT TAKE WIDE')
    args=parser.parse_args()
    print(json.dumps(verify(args.exe.resolve(strict=True),*[tuple(p.resolve(strict=True) for p in group)
                                                           for group in (args.first,args.second)])))
