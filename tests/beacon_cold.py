"""Check a from-text CPU take, including a real pause and the full sampling trail."""
import argparse
import json
from pathlib import Path
import wave

from beacon_check import BASE,session,media,compile_take,digest,m,orbit,plan,content
from engine import budget
from assets import paths


def check(nex,cache,weights,output,photo_first=False,probe=False):
    # In the offline Docker run we had no encoder during the first pass.
    # Render a paused photo selection first, then encode the same take
    # after the encoder has been mounted. Hosted CI samples in film mode.
    early=m.manifest(output/'pause.json')
    folder=output/'cinema'
    line=BASE
    def read(root,option):
        a=session.parse([line,'--backend','cpu','--nex',str(nex),'--cache',str(cache),
                         '--weights',str(weights),'--out',str(root),option,'--resume'])
        task,=session.prepare(a)
        result=session.validate(a,root/'1',task)
        index,=m.manifest(root/'catalog.json')
        assert index['receipt']==digest(root/'1/result.json')
        return result
    film=read(folder,'--render')
    sampled=read(output/'cold','--photos') if photo_first else film
    prefix,count=(1,4) if photo_first else (43,280)
    assert sampled['identity']==early['identity'] and sampled['frames'][:prefix]==early['frames']
    assert early['runs']==sampled['runs'][:1]
    assert [(r['first'],r['count']) for r in sampled['runs']]==[(0,prefix),(prefix,count-prefix)]
    assert sampled['runs'][1]['unet']==0 and not any(r['copied'] for r in sampled['runs'])
    if photo_first:
        assert all(film['frames'][r['tick']]==r for r in sampled['frames'])
        assert film['identity']==dict(sampled['identity'],ticks=list(range(280)))
        assert len(film['runs'])==1 and not film['runs'][0]['unet'] and not film['runs'][0]['copied']
    specs,_,_=compile_take(nex,plan(nex,BASE))
    records=[]
    for spec,req in specs:
        plate_dir,_=paths(cache,spec)
        side_dir=orbit.keypath(cache,spec,req)
        plate=m.manifest(plate_dir/'plate.json')
        side=m.manifest(side_dir/'side.json')
        assert side['identity']['plate']==digest(plate_dir/'plate.json')
        assert plate['backend']==side['identity']['backend']=='cpu'
        assert plate['nex']==side['identity']['nex']==digest(nex)
        assert plate['png']==digest(plate_dir/'plate.png') and side['png']==digest(side_dir/'side.png')
        stages=plate['stages']
        assert len(stages)>=2 and all(not s['cached'] and s['unet']>0 for s in stages)
        base=sum(s['unet'] for s in stages)+spec['job']['steps']
        assert base==plate['unet']==side['plate_steps']
        assert side['unet']==base+req['job']['steps']-req['start']
        records.append(dict(name=spec['role']['name'],plate=base,unet=side['unet'],
                            seconds=side['seconds'],rss_bytes=side['rss_bytes'],input=content(side)))
    assert [r['input'] for r in records]==film['identity']['inputs']
    total=sum(r['unet'] for r in records)
    assert total==early['runs'][0]['unet'] and 0<total<=budget(None,specs)
    for stem in film['audio']['stems']:
        with wave.open(str(folder/'1'/(stem+'.wav')),'rb') as f:
            assert (f.getnframes(),f.getframerate(),f.getnchannels(),f.getsampwidth())==(672000,48000,2,2)
    if probe:
        media(folder/'1')
    return dict(nex=digest(nex),sampled_frames=count,pause=prefix,actors=records,
                unet=total,film=film['exports'],seconds=sum(r['seconds'] for r in film['runs']))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','cache','weights','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--photos-first',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    print(json.dumps(check(a.nex.resolve(),a.cache,a.weights,a.output,a.photos_first,a.probe),indent=2))
