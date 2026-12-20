"""Compare the wide NEX solver with a vectorized oracle and audit real media receipts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from acting_movie import ROOT,read,sha,picture
from panorama import solve,Visibility
from checkpoints import key

CLI=ROOT/'plano'


def oracle(data):
    alpha,edges,eye,focus=data
    coverage=np.array(alpha).reshape(16,16)/255
    edges=np.array(edges).reshape(16,16)
    y,x=np.mgrid[0:16,0:16]+.5
    cx,cy,r=focus
    roi=np.hypot(32*x-cx,32*y-cy)<=r if r else np.zeros_like(x,bool)
    candidates=[]
    for shift in (0,-32,-64,384,416,448):
        pos=shift+eye
        distance=min(pos,896-pos)
        inner=coverage[:,-1 if shift<=0 else 0]
        if not 172<=distance<=356 or inner[:11].sum()>=1.3:
            continue
        for scale in range(512,897,64):
            origin=0 if shift>0 else 896-scale
            wall=x*56
            wx=np.floor((wall-shift)/32).astype(int)
            free=np.where((wx<0)|(wx>=16),1,1-coverage[y.astype(int),wx.clip(0,15)])
            spill=(free*((wall<origin)|(wall>=origin+scale))).mean()
            for top in (0,(scale-504)//2,scale-504):
                u=origin+x*scale/16-shift
                v=y*scale/16-top
                col=np.floor(u/32).astype(int)
                row=np.floor(v/32).astype(int)
                free=1-coverage[row.clip(0,15),col.clip(0,15)]
                free[(u<0)|(u>=512)]=1
                free[(v<0)|(v>=504)]=0
                ratio=(free*edges).sum()/max(1,edges.sum())
                kept=(free*roi).sum()/max(1,roi.sum())
                value=ratio+1.65*kept-.08*inner[:11].sum()-.11*inner[11:].sum()
                value-=.00145*abs(distance-264)+.00046*(896-scale)+2.1*spill
                if 2*top!=scale-504:
                    value-=.009
                candidates.append((value,[shift,scale,origin,top],ratio,kept if r else None))
    return max(candidates,key=lambda row:row[0])


def gates(exe):
    rng=np.random.default_rng(529)
    silhouette=np.zeros((16,16),int)
    silhouette[1:,3:13]=255
    patches=rng.integers(0,10000,256).tolist()
    cases=[]
    for flip,focus in [(False,[0,0,0]),(True,[35,70,45]),(False,[412,397,78])]:
        a=silhouette.copy()
        a[5:14,0 if flip else -1]=230
        cases.append([a.ravel().tolist(),patches,253.125,focus])
    for case in cases:
        _,lens,ratio,kept=oracle(case)
        for mode in ('run','interpret'):
            got=solve(exe,case,mode)
            assert [got[k] for k in ('x','span','left','top')]==lens
            assert abs(got['contrast']-ratio)<1e-8
            if kept is not None:
                assert abs(got['target']-kept)<1e-8
            else:
                assert got['target'] is None
    empty=[0]*256
    bad=[[[255]*256,patches,256,[0,0,0]],[[256]*256,patches,256,[0,0,0]],
         [empty,[-1]*256,256,[0,0,0]],[empty,patches,30,[0,0,0]],
         [empty,patches,256,[100,200,9]],[empty,patches[:-1],256,[0,0,0]]]
    for test in bad:
        try:
            solve(exe,test)
        except (subprocess.CalledProcessError,ValueError):
            continue
        raise AssertionError('accepted unsafe camera')
    camera=dict(left=0,span=512,top=4)
    surface=np.zeros((512,512,3),'f')
    audit=Visibility(surface,camera,[240,180,45])
    left=np.ones((512,512),'f')
    right=np.zeros((504,896),'f')
    measurement=audit.compare(left,right)
    assert measurement['before']==dict(area=0.,contrast=None,focus=0.)
    assert measurement['after']==dict(area=.984375,contrast=None,focus=1.)
    return dict(cases=len(cases),engines=2,refusals=len(bad))


def matched(exe,night,movie,preview,film):
    small,wide,src=[read(p/'result.json') for p in (preview,film,movie)]
    assert wide['version']=='nex-panorama/1' and wide['unet']==0
    assert small['preview'] is True and small['export'] is None and not wide['preview']
    recipe=wide['request']
    assert recipe==small['request'] and wide['camera']==small['camera']==recipe['camera']
    assert recipe['size']==[896,504] and recipe['fps']==20
    assert recipe['source']==sha(night/'result.json') and recipe['film']==sha(movie/'result.json')
    assert recipe['programs']['renderer']==src['programs'] and src['programs']['nex']==sha(exe)
    for name,digest in recipe['programs']['tools'].items():
        assert Path(name).name==name
        assert sha((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)==digest
    n=src['plan']['frames']
    assert len(wide['frames'])==n==wide['export']['frames']==recipe['frames']
    assert wide['export']['mp4']==sha(film/'film.mp4') and wide['export']['samples']==n*2400
    assert [row['tick'] for row in small['frames']]==wide['reused']
    for row in small['frames']:
        k=row['tick']
        assert row==wide['frames'][k] and sha(picture(preview,k))==row['sha256']
    token=key(recipe)
    for k,row in enumerate(wide['frames']):
        assert row['tick']==k and row['camera']==token
        assert sha(picture(film,k))==row['sha256'] and row['input']==src['frames'][k]['sha256']
        for item in row['visibility'].values():
            assert all(x is None or 0<=x<=1 for x in item.values())
    def minimum(side,metric):
        nums=[row['visibility'][side][metric] for row in wide['frames']]
        return min(nums) if None not in nums else None
    return dict(frames=n,photos=len(small['frames']),camera=wide['camera'],
                min_contrast=[minimum(k,'contrast') for k in ('before','after')],
                min_focus=[minimum(k,'focus') for k in ('before','after')])


def refusals(exe):
    with tempfile.TemporaryDirectory() as directory:
        temp=Path(directory)
        out=temp/'new'
        temp.joinpath('alias').symlink_to(temp,target_is_directory=True)
        bad=[['--foco','x,1,32'],['--foco','512,0,26'],['--foco','0,100,4'],['--foto','2,2'],
             ['--foto','280'],['--cache',out],['-o',temp],['-o',temp/'inside'],['-o',temp/'alias/new']]
        for args in bad:
            p=subprocess.run([CLI,temp,'--nex',exe,*args],capture_output=True,timeout=20)
            assert p.returncode==2 and not p.stdout and b'error:' in p.stderr and b'Traceback' not in p.stderr
            assert not out.exists()
    return len(bad)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--match',nargs=4,type=Path,metavar=('NIGHT','MOVIE','PHOTOS','WIDE'))
    a=p.parse_args()
    exe=a.nex.resolve()
    if a.match:
        report=matched(exe,*a.match)
    else:
        report=gates(exe)
        report['cli_refusals']=refusals(exe)
    print(json.dumps(report,separators=(',',':')))
