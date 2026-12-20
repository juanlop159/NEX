"""Verify lateral detail independently of the eye solver and the codec."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lumen_eyes import ROOT,HERE,audio,clock,digest
from lumen_rgb import raw,receipt,key
from ocular import Geometry,inspect_take,packets
from PIL import Image
import cv2
import tempfile
from lumen_flag import protected
from flank import chart_uv, transfer


def detail(rgb):
    signal=rgb.astype('f')@np.array([.299,.587,.114],'f')
    return signal-cv2.GaussianBlur(signal,(0,0),2)


class Follow:
    """Compare in the donor's coordinates, separately across each unbroken shot."""
    def __init__(self,photo):
        with Image.open(photo) as src:
            self.tex=np.asarray(src)
        self.offset=[]
        self.correlations=[]
        self.motion=[]
        self.previous=None

    def sample(self,exe,chart,row,k,x,y,diff):
        u,v,mask=chart_uv(chart,row)
        assert not (diff&(mask<=0)).any(),k
        # Brightness drift is evaluated on all supported pixels, including unchanged pixels.
        self.offset.append(abs(float((y.astype('f')-x)[mask>0].mean())))
        if abs(row[1])<15:
            return
        if k in (66,142):
            with tempfile.TemporaryDirectory() as tmp:
                inputs=exe,Path(tmp),x,self.tex,(u,v,mask),6.
                assert np.array_equal(transfer(*inputs),transfer(*inputs,mode='interpret'))
        use=mask>.45
        assert use.sum()>500,k
        ref=cv2.remap(self.tex,u-.5,v-.5,cv2.INTER_LINEAR)
        # Independent bilinear reference. A shifted patch is a negative control.
        donor=detail(ref)
        pair=np.stack([detail(t)[use] for t in (x,y)])
        cor=np.corrcoef([*pair,donor[use],np.roll(donor,11,1)[use]])
        self.correlations.append([cor[0,2],cor[1,2],cor[1,3]])
        cells,idx=np.unique(v[use].astype(int)*768+u[use].astype(int),return_index=True)
        if self.previous is not None and self.previous[0]==k-1:
            _,old,signal=self.previous
            common,i,j=np.intersect1d(old,cells,assume_unique=True,return_indices=True)
            assert len(common)>200
            self.motion.append(np.mean(np.abs(signal[:,i]-pair[:,idx[j]]),axis=1))
        self.previous=(k,cells,pair[:,idx])

    def report(self):
        c=np.mean(self.correlations,axis=0)
        assert c[1]>max(c[0],c[2]) and max(self.offset)<3,(c,max(self.offset))
        return dict(poses=len(self.correlations),max_drift=max(self.offset),correlations=c.tolist(),
                    transitions=len(self.motion),step=np.mean(self.motion,axis=0).tolist())


def compare(exe,a,orig,specs,rows,baseline,job,pause):
    before,after=[receipt(base/'turn') for base in (baseline,job)]
    left,right=[doc['identity']['continuity'] for doc in (before,after)]
    plates={str(i):sha for i,(_,sha) in a.views.items()}
    assert 'lateral' not in left and len(set(plates.values()))==2
    extra={file:digest(HERE/file) for file in ('flank.py','regrain.nex','surface_detail.py')}
    assert right==dict(left,lateral=dict(level=100,plates=plates),programs={**left['programs'],**extra})
    assert right['nex']==digest(exe) and right['driver']==digest(ROOT/'ojos')
    assert before['lens']==after['lens'] and before['response_lens']==after['response_lens']
    assert before['audio']==after['audio']
    for keyname in ('music','accent','air','resonance'):
        name=keyname+'.wav'
        assert digest(a.media/name)==digest(baseline/'kit'/name)==digest(job/'kit'/name)
    movie=job/'kit/film.mp4'
    clock(movie,True)
    assert packets(movie)==packets(a.media/'film.mp4')
    assert audio(movie)==audio(baseline/'kit/film.mp4')
    if pause:
        checkpoint=json.loads(pause.read_bytes())
        assert checkpoint['identity']==after['identity']
        assert checkpoint['frames']==after['frames'][:79]
        assert [(r['first'],r['count']) for r in after['runs']]==[(0,79),(79,201)]
    assert all(r['unet']==0 for r in after['runs'])
    charts=[]
    tracks=[Follow(a.views[i][0]) for i in range(2)]
    counts=[0,0]
    rgb=[]
    changed=checked=0
    try:
        for role,p in enumerate((a.performer,a.partner)):
            assert p['role']==role
            charts.append(Geometry(exe,a.cache,orig,specs,role,p['subject']))
        for k,row in enumerate(rows):
            role=int(row[0])
            x=raw(baseline/'turn',before,k)
            y=raw(job/'turn',after,k)
            rgb.append(key(y))
            diff=(x!=y).any(-1)
            frame=after['frames'][k]
            n=int(diff.sum())
            assert frame==dict(before['frames'][k],sha256=frame['sha256'],lateral_pixels=n)
            if n:
                assert abs(row[1])>10
                zone=protected(charts[role],row)
                assert not (diff&zone).any(),k
                changed+=n
                checked+=int(zone.sum())
                counts[role]+=1
                tracks[role].sample(exe,charts[role],row,k,x,y,diff)
        assert min(counts)>30 and checked>changed
        return dict(frames=counts,pixels=changed,protected=checked,rgb=rgb,
                    actors={person:t.report() for person,t in zip(('vera','eli'),tracks)})
    finally:
        for chart in charts:
            chart.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--jobs',type=Path,nargs=2)
    p.add_argument('--checkpoint',type=Path)
    args=p.parse_args()
    scene=HERE/'vera/set'
    exe=args.nex.resolve()
    a=SimpleNamespace(nex=exe,source=scene/'turn',control=scene/'scene/control',cache=scene.parent/'cast',
                      video=True,actor='vera',lateral=100,respuesta={},media=scene/'kit')
    _,orig,specs,rows,_=inspect_take(a)
    assert args.jobs or not args.checkpoint
    result={'plates':len(a.views)}
    if args.jobs:
        result.update(compare(exe,a,orig,specs,rows,*args.jobs,args.checkpoint))
    print(json.dumps(result,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
