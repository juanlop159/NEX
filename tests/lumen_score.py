"""Artist cues, exact equivalence to separate passes and optional Iria/Eli replay."""
import argparse
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from lumen_eyes import HERE, m, digest
from lumen_fixation import scene
from fixation import options, parse, project, resolve


def command(text, power=100):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    options(parser,parser.add_mutually_exclusive_group())
    a=parser.parse_args(['--mirada',text,'--reflejo',str(power)])
    parse(parser,a)
    assert a.wet
    return a.mirada


def check(exe):
    assert command('escena')==dict(start=-1,stop=-1,reflection=100)
    assert command('camara@0-8',16)==dict(start=0,stop=8,reflection=16)
    assert command('cerca@10-18')==dict(start=10,stop=18,reflection=100,near=True)
    for bad in ('','escena:0','camara@0','cerca@270','cerca@10:101','cerca@09-16',
                'cerca@100,','cerca@100:-1','cerca@10:1.5','cerca@１9',','.join(['cerca@10']*13)):
        try:
            with redirect_stderr(io.StringIO()):
                command(bad)
        except SystemExit as exc:
            assert exc.code==2
        else:
            raise AssertionError(bad)
    rows=np.tile(scene(),(9,1))[:280]
    k=np.arange(280)
    rows[:,0]=((k>=82)&(k<146))|(k>=211)
    rows[71,11]=1.
    original=rows.copy()
    rig={'eyes':[[185,200,25,8,.1],[300,206,22,9,-.05]]}
    style={'eyes':[[0,0,12],[0,0,9]]}
    text='camara@10:0,cerca@20-28,cerca@acento:100,camara@regreso:65'
    schedule=[[0,20,0,0],[20,28,1,80],[47,67,1,100],[146,166,0,65]]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for engine in ('run','interpret'):
            for bad in ('cerca@71','camara@acento,cerca@60','camara@80-89:70'):
                try:
                    resolve(exe,tmp,rows,0,136800,command(bad),engine)
                except ValueError as error:
                    assert 'invalid cue score' in str(error)
                else:
                    raise AssertionError(bad)
            score=resolve(exe,tmp,rows,0,136800,command(text,80),engine)
            assert score['score']==schedule
            args=exe,tmp,rows,rig,0
            gaze,light,angles,weight,power=project(*args,score,engine,style)
            expected,lamps,roll,w,p=project(*args,command('escena',80),engine,style)
            for first,last,near,level in schedule:
                actor='cerca' if near else 'camara'
                sliced=slice(first,last+1)
                single=project(*args,command(f'{actor}@{first}-{last}'),engine,style)
                expected[sliced]=single[0][sliced]
                w[sliced]=single[3][sliced]
                # Independent quintic ramp values at 20 fps, before travel limiting.
                ramp=np.array([0,53/512,.5,459/512,1])
                p[sliced]=level/100
                p[first:first+5]=(80+(level-80)*ramp)/100
                p[last-4:last+1]=(80+(level-80)*ramp[::-1])/100
            for x,y in zip((gaze,light,angles,weight,power,rows),(expected,lamps,roll,w,p,original)):
                np.testing.assert_array_equal(x,y)
    return dict(engines=2,frames=280,cues=4)


def replay(folders,pause):
    a,b,c=[m.manifest(folder/'result.json') for folder in folders]
    cfg=b['identity']['continuity']
    assert cfg['fixation']['score']==[[47,67,1,100],[146,166,1,65]]
    assert cfg['programs']['cues.nex']==digest(HERE/'cues.nex')
    assert a['identity']['continuity']['fixation']==dict(start=-1,stop=-1,reflection=100)
    assert c['identity']==dict(b['identity'],continuity=dict(cfg,reuse=digest(folders[0]/'result.json')))
    assert a['identity']==dict(b['identity'],continuity=a['identity']['continuity'])
    assert a['audio']==b['audio']==c['audio'] and a['audio']['accent_sample']==136800
    assert b['frames']==c['frames'] and b['lens']==c['lens'] and b['exports']==c['exports']
    assert len(a['frames'])==len(b['frames'])==280
    assert sum(r.get('reused',0) for r in c['runs'])==242
    assert all(r['unet']==0 for doc in (a,b,c) for r in doc['runs'])
    if pause:
        cp=m.manifest(pause)
        assert cp['identity']==c['identity'] and cp['frames']==c['frames'][:52]
        assert cp['runs']==c['runs'][:1] and c['runs'][1]['first']==52
    delta=[]
    for k,(x,y) in enumerate(zip(a['frames'],b['frames'])):
        assert x['eyes']['input']==y['eyes']['input']
        if x['sha256']!=y['sha256']:
            delta.append(k)
        else:
            assert x==y
        for folder,item in zip(folders,(x,y,y)):
            path=folder/f'frame_{k:03d}.png'
            assert not path.is_symlink() and digest(path)==item['sha256']
        assert not (folders[0]/path.name).samefile(folders[2]/path.name)
    assert delta==list(range(48,67))+list(range(147,166))
    for folder,doc in zip(folders,(a,b,c)):
        for name,sha in {**doc['audio']['stems'],**doc['exports']}.items():
            assert digest(folder/(name+'.wav' if name in doc['audio']['stems'] else name))==sha
    return dict(frames=280,changed=len(delta),reused=242,unet=0,pause=bool(pause))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--job',nargs=3,type=Path,metavar=('SCENE','DIRECT','REUSE'))
    parser.add_argument('--checkpoint',type=Path)
    a=parser.parse_args()
    print(json.dumps(replay(a.job,a.checkpoint) if a.job else check(a.nex.resolve())))
