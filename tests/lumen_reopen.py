"""Check the release schedule and, optionally, a full lossless reopening pass."""
import argparse
import contextlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes import ROOT,HERE,digest,audio
from lumen_rgb import receipt,raw
from chart import Chart,control,full
from continuity import ENV
from eyelid import schedule
from master import verify


def plan(exe,engine,rows):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'release.json').write_text(json.dumps(rows,allow_nan=False))
        return subprocess.run([exe,engine,HERE/'reopen.nex'],cwd=tmp,env=ENV,
                              capture_output=True,text=True,timeout=30)


def preflight(exe):
    blink=[[0,0,-1,0],[0,.06,2,.001],[0,1,2,1],[0,.15,2,.12],[0,0,-1,0]]
    cases=[(blink,[0,0,0,1-3*(.12/.38)**2+2*(.12/.38)**3,0]),
           (blink[:-1],[0]*4),(blink[:-1]+[[1,0,-1,0]],[0]*5),
           (blink[:3]+[[0,.50,2,.42],blink[4]],[0]*5),
           (blink[:3]+[[0,.25,2,.18],[0,.08,2,.01],blink[4]],
            [0,0,0,0,1-3*(.01/.38)**2+2*(.01/.38)**3,0])]
    bad=[[],[[0,0,-1,0]]*281,[[0,0,-1]],[[2,0,-1,0]],[[0,-.1,-1,0]],
         [[0,1.01,0,1]],[[0,1,2,.1]],[[0,0,0,0]],[[0,.5,-1,.4]],[[0,1,0,1.1]]]
    for engine in ['run','interpret']:
        for data,want in cases:
            p=plan(exe,engine,data)
            assert p.returncode==0,p.stderr
            got=[float(x) for x in p.stdout.splitlines()]
            assert len(got)==len(want) and np.allclose(got,want,atol=1e-12,rtol=0),(got,want)
        for data in bad:
            assert plan(exe,engine,data).returncode!=0
    print('PASS release on two engines, five schedules and ten refusals each')


def check(exe,scene,show,out,cache):
    source=scene/'scene/control'
    base,specs,rows,_=control(exe,source)
    prev=show/'final'
    before=receipt(prev)
    after=receipt(out)
    proof=after['identity']
    assert proof['version']=='nex-reopen/1' and after['unet']==0
    assert proof['performance']==digest(prev/'result.json')
    assert proof['control']==digest(source/'result.json')
    assert proof['night']==digest(scene/'turn/result.json') and proof['compiler']==digest(exe)
    assert proof['programs']['parpadeo']==digest(ROOT/'parpadeo')
    assert proof['programs']['reopen.nex']==digest(HERE/'reopen.nex')
    assert before['identity']['directed'] and before['identity']['original']==proof['control']
    motion=schedule(exe,rows,'interpret',lashes=True)
    expected=[k for k in range(279) if 0<=motion[k,1]<k and 0<motion[k,2]<.38
              and rows[k,0]==rows[k+1,0] and rows[k+1,11]<=.04]
    assert expected==[j['tick'] for j in after['changes']] and expected
    changes={v['tick']:v for v in after['changes']}
    with contextlib.ExitStack() as stack:
        actors=[]
        for role in [0,1]:
            actor=Chart(exe,cache,base['identity'],specs,role)
            stack.callback(actor.close)
            actors.append(actor)
        for k,row in enumerate(rows):
            a,b=raw(prev,before,k),raw(out,after,k)
            assert before['frames'][k]['role']==after['frames'][k]['role']==row[0]
            assert before['frames'][k]['yaw']==after['frames'][k]['yaw']==row[1]
            mask=(a!=b).any(2)
            if k not in changes:
                assert not mask.any() and before['frames'][k]==after['frames'][k],k
                continue
            info=changes[k]
            assert int(mask.sum())==info['pixels']>0
            t=motion[k,2]/.38
            assert abs(info['weight']-(1-3*t*t+2*t*t*t))<1.e-12
            actor=actors[int(row[0])]
            # Independent bound in the eye basis. Never change the brows, cheeks or jaw.
            uv=full(actor.sample(row)[...,:2])[mask]
            seen=np.zeros(len(uv),dtype=bool)
            for x,y,r,h,angle in actor.rig['eyes']:
                c,s=np.cos(angle),np.sin(angle)
                xy=(uv-[x,y])@np.array([[c,-s],[s,c]])
                seen|=(np.abs(xy)<[r,h*1.25]).all(1)
            assert seen.all(),k
    for stem,sha in base['audio']['stems'].items():
        assert digest(out/(stem+'.wav'))==digest(prev/(stem+'.wav'))==sha
    assert audio(prev/'film.mp4')==audio(out/'film.mp4')
    assert digest(out/'film.mp4')==after['exports']['film.mp4']
    master=out/'master.mkv'
    result=verify(master,out,after['frames'],out/'resonance.wav')
    assert after['master']==dict(result,sha256=digest(master))
    print(json.dumps(dict(changed=expected,unchanged=280-len(changes),
                          pixels=sum(i['pixels'] for i in changes.values()),**result)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--film',nargs=3,type=Path,metavar=('SET','ACTUAR','RELEASE'))
    parser.add_argument('--cache',type=Path,default=Path('reparto'))
    a=parser.parse_args()
    exe=a.nex.resolve()
    preflight(exe)
    if a.film:
        check(exe,*a.film,a.cache)
