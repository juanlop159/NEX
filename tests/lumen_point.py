"""Cross-check physical rays, pupil animation, strokes, RGB and audio for --fijar 8."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from lumen_eyes import HERE,ROOT,audio,clock,content,digest
from lumen_rgb import raw,receipt
from lumen_binocular import EYES,rotation,stage,triangulate
from ocular import Geometry,inspect_take,packets
from chart import full
from eyelid import local
from fixation import accommodate,project
from cap import chief


def optics(exe,tmp,rows,chart,prior,lens,side):
    role=chart.role
    old=prior['fixation']
    f=lens['fixation']
    cue=f['cue']
    marks=[[side*(1-2*role),0,8]]*(2-role)
    assert cue==dict(old['cue'],points=marks)
    assert lens==dict(prior,fixation=f)
    assert f==dict(old,axes=f['axes'],cue=cue,pupil=f['pupil'])
    target=np.array(marks[0],float)+[0,0,.94]
    delta=np.diff(np.array(chart.rig['eyes'])[:,:2],axis=0)[0]
    roll=np.arctan2(delta[1],delta[0])
    aimed,lights,angles,w,exposure=project(exe,tmp,rows,chart.rig,role,cue,style=chart.style)
    axes=chief(exe,tmp,chart.rig,aimed,angles=angles)
    for name,array in [('lights',lights),('axes',axes),('envelope',w),('radiance',exposure)]:
        assert content(array.tolist())==f[name]
    radii=accommodate(exe,tmp,rows,aimed,angles,w,cue)
    assert content(radii.tolist())==f['pupil']
    assert np.array_equal(radii,accommodate(exe,tmp,rows,aimed,angles,w,cue,'interpret'))
    # Independently project from the moving head into the fixed set,
    # without using the inverse rotation or disparity formula in NEX.
    gap=miss=0.
    base=rows[:,19]
    expected=base.copy()
    for start,stop,_,power in cue['score']:
        memory=0.
        history=[]
        for k in range(start+1,stop):
            r=rows[k]
            assert r[0]==role
            head,centre=stage([role,r[1],r[34],r[35]]+[0]*17+list(r[36:38]),roll)
            local_rays=np.array([rotation(0,1,angle)@axis[:3] for angle,axis in zip(angles,axes[k])])
            hit,split=triangulate(centre+EYES@head.T,local_rays@head.T)
            gap=max(gap,split)
            if w[k]==1:
                miss=max(miss,float(np.linalg.norm(hit-target)))
                assert exposure[k]==power/100
            chord=np.linalg.norm(local_rays[1]-local_rays[0])
            original=np.linalg.norm(r[44:47]-r[47:50])
            history.append(np.clip(2.2*(chord-original),0,.18))
            if len(history)>4:
                change=history[-5]-memory
                memory+=change*(.3 if change>0 else .1)
                expected[k]*=1-w[k]*memory
    assert max(miss,gap)<1e-9
    np.testing.assert_allclose(radii,expected,rtol=0,atol=1e-12)
    assert np.array_equal(radii[w==0],base[w==0])
    # The original partner is already closer on both returns. Only
    # the accent has increased convergence. Enforce the exact support.
    assert np.all(radii<=base)
    assert np.flatnonzero(radii<base).tolist()==(list(range(52,67)) if role==0 else [])
    return w,dict(gap=gap,miss=miss,peak=float(np.max(1-radii/base)),
                  constricted=int((radii<base).sum()),full=int((w==1).sum()))


def compare(exe,a,base,take,checkpoint,side):
    _,orig,specs,rows,_=inspect_take(a)
    before,after=[receipt(q/'turn') for q in (base,take)]
    left,right=[doc['identity']['continuity'] for doc in (before,after)]
    assert right['driver']==digest(ROOT/'ojos') and right['nex']==digest(exe)
    extra={'accommodation.nex':digest(HERE/'accommodation.nex')}
    assert right==dict(left,fixation=right['fixation'],programs={**left['programs'],**extra},
                       response=dict(left['response'],fixation=right['response']['fixation']))
    assert after['identity']==dict(before['identity'],continuity=right)
    assert after['audio']==before['audio']
    for name,sha in before['audio']['stems'].items():
        assert sha==digest(base/'kit'/(name+'.wav'))==digest(take/'kit'/(name+'.wav'))
    for doc,job in [(before,base),(after,take)]:
        movie=job/'kit/film.mp4'
        assert digest(movie)==doc['exports']['film.mp4']
        clock(movie,True)
        assert packets(movie)==packets(a.media/'film.mp4')
        assert all(r['unet']==0 for r in doc['runs'])
    assert audio(base/'kit/film.mp4')==audio(take/'kit/film.mp4')
    if checkpoint:
        state=json.loads(checkpoint.read_bytes())
        assert state['identity']==after['identity'] and state['frames']==after['frames'][:57]
        assert [(r['first'],r['count']) for r in after['runs']]==[(0,57),(57,223)]
    charts=[]
    data={}
    weights=[]
    total=0
    changed=[]
    try:
        for role,(person,key,method) in enumerate([(a.performer,'lens',right),(a.partner,'response_lens',right['response'])]):
            assert method['performer']==person and person['role']==role
            assert after[key]['fixation']['cue']==method['fixation']
            chart=Geometry(exe,a.cache,orig,specs,role,person['subject'])
            charts.append(chart)
            with tempfile.TemporaryDirectory() as tmp:
                w,report=optics(exe,Path(tmp),rows,chart,before[key],after[key],side)
            weights.append(w)
            data[person['actor']]=report
        for k,row in enumerate(rows):
            role=int(row[0])
            x,y=raw(base/'turn',before,k),raw(take/'turn',after,k)
            mask=(x!=y).any(-1)
            n=int(mask.sum())
            active=weights[role][k]>0 and row[11]<=.04
            assert bool(n)==active,(k,n,row[11])
            prev,frame=before['frames'][k],after['frames'][k]
            assert frame==dict(prev,sha256=frame['sha256'],eyes=dict(prev['eyes'],changed=frame['eyes']['changed']))
            if n:
                chart=charts[role]
                uv=full(chart.sample(row))[mask]
                allowed=np.zeros(n,bool)
                for eye in chart.rig['eyes']:
                    q,b=local(uv,eye)
                    allowed|=(abs(q)<1.26)&(abs(b)<2.2)
                assert allowed.all(),k
                total+=n
                changed.append(k)
        assert changed
        return dict(optics=data,changed=changed,pixels=total,identical=280-len(changed),stems=4)
    finally:
        for chart in charts:
            chart.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--jobs',required=True,nargs=2,type=Path)
    p.add_argument('--original',type=Path,help='raw take with adjacent cast directory')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--side',type=int,default=0,choices=[0,3])
    cfg=p.parse_args()
    exe=cfg.nex.resolve()
    scene=cfg.original or HERE/'vera/set'
    a=SimpleNamespace(nex=exe,source=scene/'turn',control=scene/'scene/control',cache=scene.parent/'cast',
                      video=not cfg.original,actor=None,respuesta={},media=scene/('turn' if cfg.original else 'kit'))
    result=compare(exe,a,*cfg.jobs,cfg.checkpoint,cfg.side)
    print(json.dumps(result,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
