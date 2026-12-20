"""Measure real work in a paired NEX preview and reject stale shared frames."""
import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lumen_eyes import HERE, Image, digest, m
from cap import Cornea
from eyelid import Eyelids
import moment


def guards():
    # A difference in lighting can be local to a single event in a longer
    # performance. It must invalidate reuse even with identical global power.
    one=dict(cornea=True,skin=False,programs={'chart.py':'a','cap.py':'b'},
             fixation=dict(reflection=100,score=[[47,67,1,100],[146,166,1,65]]))
    two=dict(one,pestanas=True,programs={**one['programs'],'lashes.py':'c','lash.nex':'d'})
    assert moment.common(one)==moment.common(two)
    assert moment.common(one)!=moment.common(dict(two,programs={**two['programs'],'cap.py':'z'}))
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        stage=root/'derived'
        stage.mkdir()
        path=root/'part_000.png'
        Image.new('RGB',(704,396)).save(path)
        ref=dict(first=0,focus=1,stop=2,source='take',inputs={},programs={},method=one,
                 rgb={'0':hashlib.sha256(bytes(704*396*3)).hexdigest()})
        def reject(label,method,error):
            try:
                moment.render(SimpleNamespace(moment=label),stage,None,'take',np.zeros((2,12)),0,
                              (0,1,2),{}, {},method,{},None,None,None,(root,ref))
            except ValueError as exc:
                assert str(exc)==error,str(exc)
            else:
                raise AssertionError('invalid reuse accepted')
        different=dict(two,fixation=dict(reflection=100,score=[[47,67,1,100],[146,166,1,64]]))
        reject('cierres',different,'different blink controls')
        reject('partitura',two,'different blink controls')
        ref['first']=1
        reject('cierres',two,'different blink controls')
        ref['first']=0
        Image.new('RGB',(704,396),(0,0,1)).save(path)
        reject('cierres',two,'changed shared frame')
    print(json.dumps(dict(rejected=4)))


def measure(exe,scene,cast,label,out):
    assert label in ('cierres','partitura')
    args=[str(HERE.parents[1]/'muestra'),str(scene),label,'--video','--cache',str(cast),
          '--nex',str(exe),'--mirada','cerca@acento,cerca@regreso:65','-o',str(out)]
    calls=Counter()
    ticks=[]
    log=io.StringIO()
    with ExitStack() as stack:
        def instrument(owner,name,group):
            previous=getattr(owner,name)
            def counted(*a,**kw):
                calls[group]+=1
                if group=='cornea':
                    ticks.append(a[1])
                return previous(*a,**kw)
            stack.enter_context(patch.object(owner,name,counted))
        instrument(Cornea,'__init__','calibrate')
        instrument(Cornea,'frame','cornea')
        instrument(Eyelids,'frame','lids')
        instrument(moment,'extract','audio')
        stack.enter_context(patch.object(sys,'argv',args))
        stack.enter_context(redirect_stdout(log))
        runpy.run_path(args[0],run_name='__main__')
    report=json.loads(log.getvalue())
    if label=='cierres':
        expected=[19,70,170]
        blink={k for c in expected for k in range(c-1,c+4)}
        assert calls==dict(calibrate=1,cornea=45,lids=30,audio=3)
        assert ticks==[k for c in expected for k in range(c-10,c+10) if k not in blink]
        tags=['base','pestanas']
        assert report['changed']==[5]*3
    else:
        expected=[57,156]
        assert calls==dict(calibrate=2,cornea=84,audio=4)
        assert ticks==[k for c in expected for k in range(c-10,c+11)]*2
        tags=['escena','gesto']
        assert report['changed']==[19,19]
    assert report['at']==expected and report['unet']==0
    for k in expected:
        x,y=[out/str(k)/tag for tag in tags]
        a,b=[m.manifest(d/'receipt.json') for d in (x,y)]
        assert a['inputs']==b['inputs']
        assert not (x/'mix.wav').samefile(y/'mix.wav')
        assert digest(x/'mix.wav')==digest(y/'mix.wav')==a['files']['mix.wav']==b['files']['mix.wav']
        assert not (x/'focus.png').samefile(y/'focus.png')
    print(json.dumps(dict(report,calls=calls),separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',nargs=5,metavar=('EXE','SCENE','CAST','LABEL','OUT'))
    opt=parser.parse_args()
    if opt.job:
        measure(*map(Path,opt.job[:3]),opt.job[3],Path(opt.job[4]))
    else:
        guards()
