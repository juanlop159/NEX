"""Compare a portable plan with the existing commands and the final decoded movie."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CASES=[
    ['Eli','izq15 duda der12 alerta frente calma pad','--place',
     'night train platform, wet pavement, red signal light','--rain'],
    ['Luz','der17 alerta izq15 dudax2 frente sonrie cuerdas largo',
     '--seed','5957','--place','small jazz club stage, grand piano, amber lamps, midnight','--side','-1'],
    ['adult woman, curly black hair, red scarf','left16 doubt right17 alert front calm piano',
     '--place','railway station, brass clock, amber light, midnight','--seed','5957'],
]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test(kit,d):
    home=d/'empty'
    home.mkdir()
    env=dict(os.environ,HOME=str(home),NEX_NO_UPDATE='1',PYTHONNOUSERSITE='1',
             PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(d/'cache'))
    env.pop('PYTHONPATH',None)
    refused=[]

    def call(program,*args,reject=None):
        p=subprocess.run([program,*args],cwd=d,env=env,capture_output=True,timeout=120)
        if reject:
            assert p.returncode==2 and b'Traceback' not in p.stderr,(reject,p.returncode,p.stderr[:300])
            refused.append(reject)
            return
        assert p.returncode==0,(args,p.stderr[:500])
        return json.loads(p.stdout)

    summaries=[]
    for i,brief in enumerate(CASES):
        project=d/f'take {i}'
        spec=call(ROOT/'rueda',*brief,'--cine','--contorno')
        reply=call(kit/'cine',*brief,'-o',project)
        assert reply==dict(job='job.json',seed=spec['seed'],frames=spec['plan']['frames'],
                           fps=20,unet=0,budget=58)
        assert sorted(p.name for p in project.iterdir())==['job.json']
        data=read(project/'job.json')
        assert data['request']==spec
        assert call(kit/'cine',project)==reply
        copydir=d/f'new host {i}'
        call(ROOT/'cine',*brief,'-o',copydir)
        assert (project/'job.json').read_bytes()==(copydir/'job.json').read_bytes()
        summaries.append([spec['seed'],spec['plan']['frames'],(project/'job.json').stat().st_size])

    run=kit/'cine'
    call(run,*brief,'-o',project,reject='existing project')
    call(run,project,'--side','1',reject='implicit edit')
    call(run,*brief,'--cpu','58','-o','forbidden',reject='render before plan')
    call(run,project,'--metal','58','--cpu','58',reject='two backends')
    call(run,project,'--audio','--cpu','58',reject='mix and render')
    call(run,project,'--cpu','57',reject='invalid spend')
    call(run,project,'--weights',home,reject='unscoped weights')
    call(run,project,'--cpu','0','--weights',home,reject='missing checkpoint')
    call(run,project,'--audio','--seed','1',reject='new seed')
    call(run,'Eli','right21 calm piano','-o','forbidden',reject='bad turn')
    alias=d/'alias'
    alias.symlink_to(project,target_is_directory=True)
    call(run,alias,reject='linked project')
    job=project/'job.json'
    before=job.read_bytes()
    edits=[('direction','seed',False),('direction','side',1.0),('direction','rain',0),
           ('direction','exe','nex'),('direction','line','front smile piano'),
           ('request','unet',0),('request','seed',1),('request','iris',False)]
    for section,k,v in edits:
        broken=copy.deepcopy(data)
        broken[section][k]=v
        job.write_text(json.dumps(broken,sort_keys=True,separators=(',',':'))+'\n')
        call(run,project,'-a',reject='changed '+section+'.'+k)
    job.write_bytes(before+b' ')
    call(run,project,reject='trailing data')
    job.write_bytes(before)
    assert not (d/'forbidden').exists() and not (project/'rodaje').exists()
    assert not (project/'audio').exists()
    job.rename(d/'saved')
    job.symlink_to(d/'saved')
    call(run,project,reject='linked plan')
    assert not any(home.iterdir())
    return dict(plans=summaries,rejected=refused)


def movie(project):
    # Independent of the launcher's postcondition. Compare every sample, and
    # decode the delivered AAC to distinguish stale audio from stale metadata.
    shoot=project/'rodaje'
    take=shoot/'toma'
    preview=project/'audio'
    request=read(project/'job.json')['request']
    assert request==read(shoot/'request.json')['request']
    report=read(shoot/'result.json')
    m=read(take/'result.json')
    assert m['plan']==request['plan'] and request['contour'] and request['iris'] and request['volume']
    assert report['unet']==request['unet']==58
    assert sum(s['unet'] for s in m['stages'])==58
    n=m['plan']['frames']
    count=n*2400
    assert len(m['frames'])==n and (take/'cue.json').read_bytes()==(preview/'cue.json').read_bytes()
    for name in ('music','air','accent','resonance'):
        f=name+'.wav'
        assert sha(preview/f)==sha(take/f)==m['audio']['stems'][name]
        with wave.open(str(preview/f),'rb') as w:
            assert w.getparams()[:4]==(2,2,48000,count)
            if name=='resonance':
                pcm=np.frombuffer(w.readframes(count),'<i2').astype(float)
    file=take/'film.mp4'
    assert report['mp4']==m['exports'][file.name]==sha(file)
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',file,
                                 '-map','0:a','-f','s16le','-'],timeout=90)
    assert count*4<=len(raw)<(count+1024)*4
    audio=np.frombuffer(raw,'<i2',count=2*count).astype(float)
    err=float(np.linalg.norm(audio-pcm)/np.linalg.norm(pcm))
    assert err<.04,err
    return dict(frames=n,samples=count,stems=m['audio']['stems'],mp4=report['mp4'],
                parent=m['parent'],iris=m['iris']['status'],aac_relative_error=err)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kit',type=Path,default=ROOT)
    ap.add_argument('--movie',type=Path)
    args=ap.parse_args()
    if not __debug__:
        ap.error('enable assertions')
    if args.movie:
        print(json.dumps(movie(args.movie)))
    else:
        with tempfile.TemporaryDirectory() as td:
            print(json.dumps(test(args.kit.resolve(),Path(td))))
