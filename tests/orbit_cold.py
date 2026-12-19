"""Audit a local or hosted text-only shoot, including fresh stages and selected audio/frames."""
import argparse
import json
import os
from pathlib import Path
import wave

from orbit_check import media
from orbit_measure import s,m,digest,picture
from desk import recovered,score,content

TEXT='a=Nai Eli tren/f=@a 61 132 158 217/m=@a music'


def check(a):
    root=a.out
    film=root/'a'
    tasks=score(a.nex,TEXT)
    assert m.manifest(root/'score.json')==tasks
    book=m.manifest(root/'book.json')
    assert m.manifest(root/'progress.json')==book
    assert set(book)=={'a','f','m'} and [book[t['name']]['task'] for t in tasks]==tasks
    assert digest(film/'result.json')==book['a']['receipt']
    doc=recovered(film,tasks[0],a)
    assert len(doc['runs'])==1 and doc['runs'][0]['first']==0 and not doc['runs'][0]['copied']
    job=tasks[0]['job']
    specs,rows,cue=s.compile_job(a.nex,job)
    assert m.manifest(film/'cue.json')==cue
    sides=[]
    for index,(spec,req) in enumerate(specs):
        d=s.keypath(a.cache,spec,req)
        side=m.manifest(d/'side.json')
        assert digest(d/'side.png')==side['png']
        assert content(side)==doc['identity']['inputs'][index]
        paths,_=m.paths(a.cache,spec)
        front=m.manifest(paths/'plate.json')
        assert side['identity']['plate']==digest(paths/'plate.json')
        assert front['png']==digest(paths/'plate.png')
        stages=front['stages']
        assert stages and not any(t['cached'] for t in stages)
        assert stages[0]['stage']=='0/actor' and stages[-1]['stage'].startswith('lids-')
        assert side['plate_steps']==front['unet']==sum(t['unet'] for t in stages)+spec['job']['steps']
        assert side['unet']==side['plate_steps']+req['job']['steps']-req['start']
        sides.append(dict(actor=job['pair'][index],stages=stages,plate=front['png'],
                side=side,plate_host=front['host']))
    assert doc['runs'][0]['unet']==sum(x['side']['unet'] for x in sides)
    for k in tasks[1]['ticks']:
        frame=picture(root/'f',k)
        assert digest(frame)==book['f']['files'][frame.name]==doc['frames'][k]['sha256']
    assert digest(root/'m/music.wav')==book['m']['files']['music.wav']==doc['audio']['stems']['music']
    for stem in doc['audio']['stems']:
        with wave.open(str(film/(stem+'.wav')),'rb') as f:
            assert (f.getnchannels(),f.getnframes(),f.getframerate(),f.getsampwidth())==(2,672000,48000,2)
    media(film/'film.mp4')
    original=m.manifest(s.HERE/'study/station/result.json')
    comparison=dict(missing_or_changed=[k for k,row in enumerate(doc['frames'])
                    if row['sha256']!=original['frames'][k]['sha256']],
                    same_stems=doc['audio']['stems']==original['audio']['stems'],
                    same_exports=doc['exports']==original['exports'])
    print(json.dumps(dict(text=TEXT,receipt=book['a']['receipt'],backend=a.backend,
          nex=digest(a.nex),inputs=sides,run=doc['runs'][0],comparison=comparison),indent=2))
    if a.exact:
        assert not comparison['missing_or_changed'] and comparison['same_stems'] and comparison['same_exports']


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','weights','out','nex'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    p.add_argument('--exact',action='store_true',help='require exact output hashes from the published M4 build')
    check(p.parse_args())
