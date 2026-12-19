"""No sampling. Check the NEX light controller, incremental takes and preserved frame evidence."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/beacon'))
from engine import (CAST,HERE,axis,budget,change,compile_take,content,digest,m,orbit,plan,sources)
from lighting import control,shadow
from beacon_measure import TURNS,SHOT,read_targets,face_data,obs,patch,match,summary,evaluate
from orbit_light import review
from axis_check import verify
from beacon_tokens import cases
from creator_pcm_check import evidence
from creator_rgb_check import signature

# The earlier casting client also imports a module called take.
spec=importlib.util.spec_from_file_location('beacon_session',HERE/'take.py')
session=importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)

BASE='Nai Eli tren'
EDITS='asiente+pulso/pad/sostiene'


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('bad input accepted')


def contracts(nex):
    original=plan(nex,BASE)
    specs,raw,cue=axis.timeline(nex,original['job'],original['actor'],m.manifest(CAST))
    live=control(nex,raw)
    assert np.array_equal(live,control(nex,raw,engine='interpret'))
    assert live.shape==(280,55) and np.ptp(live[146:211,16])>.5
    assert np.array_equal(live[:,:16],raw[:,:16]) and np.array_equal(live[:,21:50],raw[:,21:])
    pupil=.485
    for k,row in enumerate(live):
        target=.548-.255*live[max(0,k-4),18]
        pupil+=(.28 if target<pupil else .067)*(target-pupil)
        assert abs(pupil-row[19])<1e-12
    assert budget(None,specs)==292
    for word in ('rápido+claro','lento+bruma'):
        v=change(original,word.split('+'))
        rows=control(nex,raw,v['speed'],v['density'])
        assert np.all(rows[:,52]==v['density']) and np.any(rows[:,50]!=live[:,50])
    reject(control,nex,raw,True)
    reject(control,nex,raw[:100])
    reject(control,nex,raw,1.,float('nan'))
    reject(change,original,['bruma','bruma'])
    z=np.zeros((48,96),dtype='f')
    mask=np.ones_like(z,bool)
    assert not shadow(z,mask,25,[1,0]).any()
    z[:,47:49]=1
    a=shadow(z,mask,25,[1,0])
    b=shadow(z,mask,25,[-1,0])
    assert np.allclose(a,b[:,::-1],rtol=0,atol=1e-6)
    assert a[24,43]>.5 and a[24,52]==0 and not shadow(z,z==0,25,[1,0]).any()
    picks=[session.select(nex,live,k) for k in ('giro','reflejo','gesto')]
    assert len({tuple(row) for row in picks})==3
    def run(line,*extra):
        return session.run(session.parse([line,'--nex',str(nex),*extra]))
    reject(run,BASE+'//pad')
    reject(run,BASE+'/pad'*5)
    reject(run,BASE,'--resume')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'never'
        reject(run,BASE,'--out',str(out),'--photos','--steps','291')
        assert not out.exists()
    print('PASS light, iris, shadow, interpreter, direction, stills and budget')


def blink(path,rows):
    checks={}
    for key in ('obs','decoded'):
        faces=obs(path/(key+'.jsonl'))
        assert set(faces)==set(range(280))
        record=checks[key]=dict(missing=[k for k,f in faces.items() if not f],ratios={})
        for k in np.flatnonzero(rows[:,11]==1):
            near=[face_data(faces[t])[2:] for t in (k-4,k-3,k+4,k+5)
                  if faces[t] and rows[t,26]==rows[k,26]]
            valid=faces[k] and len(near)>=3
            record['ratios'][str(k)]=(face_data(faces[k])[2:]/np.median(near,axis=0)).tolist() if valid else None
    return checks


def media(folder):
    import json
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
                                            '-of','json',folder/'film.mp4']))['streams']
    v,a=info
    assert (v['codec_name'],v['pix_fmt'],int(v['nb_read_frames']),v['width'],v['height'],
            v['avg_frame_rate'],float(v['duration']))==('h264','yuv420p',280,704,396,'20/1',14.)
    assert (a['codec_name'],a['channels'],a['sample_rate'])==('aac',2,'48000')
    assert abs(float(a['duration'])-14)<.024


def extra(root,probe):
    from beacon_temple import compare
    night=root/'night'
    linux=root/'linux'
    repaired=root/'repair'
    for folder in (night,linux):
        d=m.manifest(folder/'result.json')
        photos=m.manifest(folder/'photos.json')
        pause=m.manifest(folder/'pause.json')
        target=photos if folder==linux else d
        first=1 if folder==linux else 43
        assert target['identity']==pause['identity'] and target['frames'][:first]==pause['frames']
        assert pause['runs']==target['runs'][:1] and target['runs'][1]['unet']==0
        assert target['runs'][1]['first']==first
        assert photos['identity']==dict(d['identity'],ticks=photos['identity']['ticks'])
        assert len(d['frames'])==280 and len(photos['frames'])==4
        assert d['identity']['sources']==sources()
        assert all(d['frames'][f['tick']]==f for f in photos['frames'])
        assert sum(r['unet'] for r in photos['runs'])==147
        assert all(not r['unet'] for r in d['runs'])
        for path in folder.glob('frame_*.png'):
            assert digest(path)==d['frames'][int(path.stem[6:])]['sha256']
        assert digest(folder/'film.mp4')==d['exports']['film.mp4']
        if probe:
            media(folder)
    verify(compare(night,repaired),m.manifest(repaired/'compare.json'))
    details=m.manifest(repaired/'temple.json')
    assert details['source']==digest(HERE/'temple.py')
    assert details['exports']['film.mp4']==digest(repaired/'film.mp4')
    for k in (78,149):
        assert details['frames'][k]['sha256']==digest(repaired/f'frame_{k:03d}.png')
    if probe:
        media(repaired)
    metrics=m.manifest(linux/'measure.json')
    assert metrics['shot']==summary(metrics['frames'],SHOT)
    assert metrics['turns']==summary(metrics['frames'],TURNS)
    assert len(metrics['mae_vs_metal'])==280 and np.isfinite(metrics['mae_vs_metal']).all()
    assert metrics['missing']==[k for k,v in obs(linux/'obs.jsonl').items() if not v]
    receipt=m.manifest(linux/'evidence.json')
    d=m.manifest(linux/'result.json')
    assert receipt['nex']==d['identity']['nex'] and receipt['film']==d['exports']
    assert d['identity']['backend']=='cpu' and receipt['unet']==147
    assert len(receipt['actors'])==2
    for role,actor in enumerate(receipt['actors']):
        side,=[m.manifest(path) for path in linux.glob('orbit-*/side.json')
               if content(m.manifest(path))==d['identity']['inputs'][role]]
        plate,=[m.manifest(path) for path in linux.glob('plate-*/plate.json')
                if digest(path)==side['identity']['plate']]
        assert side['identity']['nex']==plate['nex']==receipt['nex']
        assert plate['spec']['role']['name']==actor['name']
        assert side['unet']==actor['unet'] and plate['unet']==side['plate_steps']
        assert all(not r['cached'] for r in plate['stages'])
    print('PASS Linux cold receipts, M4 pause, temple replay and preserved partner')


def study(nex,probe):
    root=HERE/'study'
    sums=(root/'SHA256SUMS').read_text().splitlines()
    paths=set()
    for line in sums:
        sha,name=line.split('  ',1)
        p=root/name
        assert p.is_relative_to(root) and '..' not in p.parts and not p.is_symlink()
        assert len(sha)==64 and digest(p)==sha and p not in paths
        paths.add(p)
    assert paths=={p for p in root.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS','.DS_Store')}
    doc=lambda key:m.manifest(root/key/'result.json')
    station,quay=doc('station'),doc('quay')
    early=m.manifest(root/'pause.json')
    assert early['identity']==station['identity'] and station['frames'][:43]==early['frames']
    assert station['runs'][:1]==early['runs']
    assert [(r['first'],r['count']) for r in station['runs']]==[(0,43),(43,237)]
    refs=read_targets(root)
    trio={k:v for k,v in refs.items() if k!='ines'}
    scores=m.manifest(root/'measure.json')
    blinks=m.manifest(root/'blinks.json')
    hits=0
    for name in ('station','pier','quay'):
        d=doc(name)
        ident=d['identity']
        take=ident['take']
        _,rows,cue=compile_take(nex,take)
        assert ident['sources']==sources() and ident['rows']==content(rows.tolist()) and ident['audio']==content(cue)
        assert [r['tick'] for r in d['frames']]==ident['ticks']
        assert all(not r['unet'] for r in d['runs'])
        frames={r['tick']:r for r in d['frames']}
        assert all(0<=r['shadow_mean']<=1 and r['shadow_pixels']>0 for r in frames.values())
        assert all(r['wet_px']==0 for k,r in frames.items() if rows[k,11]>=.86)
        faces=obs(root/name/'obs.jsonl')
        bank=refs if name=='quay' else trio
        for k in TURNS:
            path=root/name/f'frame_{k:03d}.png'
            assert digest(path)==frames[k]['sha256'] and faces[k]
            raw=patch(path,faces[k])
            values={who:float(match(ref,raw)) for who,ref in bank.items()}
            chosen=max(values,key=values.get)
            if name!='quay':
                hits+=int(chosen==take['job']['pair'][frames[k]['role']])
            if name!='pier':
                verify(values,scores[name+'_beacon']['png']['frames'][str(k)]['scores'])
        if name=='pier':
            continue
        assert len(frames)==280 and digest(root/name/'film.mp4')==d['exports']['film.mp4']
        verify(blink(root/name,rows),blinks[name])
        source=HERE.parent/'axis/study/station' if name=='station' else root/'original-ines'
        old=m.manifest(source/'result.json')['identity']
        assert old['job']==take['job'] and old['performance']==take['actor']
        assert all(old[k]==ident[k] for k in ('inputs','nex','backend'))
        for suffix in ('control','beacon'):
            for record in scores[name+'_'+suffix].values():
                assert record['shot']==summary(record['frames'],SHOT)
                assert record['turns']==summary(record['frames'],TURNS)
        if probe:
            media(root/name)
            verify(evaluate(root/name,bank,take['job']['pair'],True),scores[name+'_beacon']['mp4'])
    lamps=review(root/'lamps')
    assert len(lamps)==12 and lamps==m.manifest(root/'lamps/peaks.json')
    print('TURNS',hits,'/8, GLINTS',sum(r['dx']>0 for pair in lamps.values() for r in pair),'/24')
    for key,movie in [('picks',quay),('stills',station)]:
        capture=doc(key+'/1')
        request=m.manifest(root/key/'request.json')
        _,rows,_=compile_take(nex,movie['identity']['take'])
        ticks=session.select(nex,rows,request['theme'])
        assert capture['identity']==dict(movie['identity'],ticks=ticks)
        assert capture['frames']==[movie['frames'][k] for k in ticks]
        for k in ticks:
            session.verify(root/key/'1',f'frame_{k:03d}.png',movie['frames'][k]['sha256'])
    parent=station
    prev=compile_take(nex,station['identity']['take'])[1]
    for i,word in enumerate(EDITS.split('/'),1):
        key='variants/'+str(i)
        d=doc(key)
        audio=doc('sound/'+str(i))
        take=change(parent['identity']['take'],word.split('+'))
        _,rows,cue=compile_take(nex,take)
        assert d['identity']==dict(station['identity'],take=take,audio=content(cue),rows=content(rows.tolist()))
        assert d['audio']['stems']==audio['audio']['stems'] and audio['take']==take and audio['cue']==content(cue)
        assert len(d['frames'])==280 and len(d['runs'])==1 and d['runs'][0]['unet']==0
        unchanged=np.flatnonzero((prev==rows).all(axis=1)).tolist()
        assert d['runs'][0]['copied']==unchanged and len(unchanged)==[255,280,232][i-1]
        assert all(d['frames'][k]==parent['frames'][k] for k in unchanged)
        if i==1:
            assert d['exports']['film.mp4']==digest(root/key/'film.mp4')
            if probe:
                media(root/key)
        parent,prev=d,rows
    for key in ('stills','picks','variants','sound'):
        request=m.manifest(root/key/'request.json')
        assert request['engine']==sources() and request['source']==digest(HERE/'take.py')
        assert request['select']==digest(HERE/'select.nex')
        for row in m.manifest(root/key/'catalog.json'):
            p=root/key/str(row['take'])/'result.json'
            assert digest(p)==row['receipt']
    assert cases()==m.manifest(root/'tokens.json')['text']
    a,b=[m.manifest(root/('rgb-'+k+'.json')) for k in ('mac','linux')]
    for key in ('station','hold'):
        assert set(a[key])==set(b[key])==set(map(str,SHOT))
        if probe:
            verify(signature(HERE.parent/'axis/study'/key),{k:r[:3] for k,r in a[key].items()})
        for k,row in a[key].items():
            assert row[:3]==b[key][k][:3] and row[1:3]==row[3:]
    if probe:
        verify(evidence(HERE.parent/'axis/study'),m.manifest(root/'pcm.json'))
    extra(root,probe)
    print('PASS',len(paths),'files, 8 stills, 12 stem receipts, 767 copied frames, 130 matched crops')


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--study',action='store_true')
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    contracts(args.nex.resolve())
    if args.study or args.probe:
        study(args.nex.resolve(),args.probe)
