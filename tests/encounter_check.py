"""Offline Encounter contracts. The optional evidence pass reads the published study without model files."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from encounter_tokens import BATCH, SHORT, cases, expand, m
from director import compose
from relief import Portrait, rotation, rays
from wide import pad, versions
from recast import matte, fingerprint
from render import WEIGHTS


def refuse(fn,reason):
    try:
        fn()
    except ValueError as exc:
        assert reason in str(exc),(reason,exc)
    else:
        raise AssertionError('accepted '+reason)


def contracts(nex):
    cases(nex)
    good,bye,dry=expand(nex,BATCH)
    assert expand(nex,'Nai Eli reunion / farewell / dry pluck')==[good,bye,dry]
    assert dry['rain']==dry['farewell']==0 and dry['voice']==1
    reverse=m.program(nex,'Eli y Nai se despiden en el muelle seco con pad')
    specs,_=compose(reverse)
    assert 'ferry' in specs[0]['job']['prompt'] and specs[1]['role']['name']=='eli'
    assert reverse['rain']==0 and reverse['farewell']==1 and reverse['voice']==2
    cast=[['iris',13,'adult woman in a wool coat',1,2],['martin',29,'adult man in a blue jacket',2,1]]
    compose(m.program(nex,'Iris Martin farewell',cast),cast)
    for line in ('Nai Nai adiós','Nai Zeta reencuentro',SHORT+' teletransporte',
                 SHORT+' / seco lluvia',SHORT+' / piano pad',SHORT+' / perfil'):
        refuse(lambda:expand(nex,line),'invalid direction')
    refuse(lambda:expand(nex,SHORT+' / lluvia'),'duplicate')
    refuse(lambda:expand(nex,SHORT+' /'),'edits')
    for fields,msg in [({'hit':True},'reaction'),({'rain':1.},'intent'),({'blinks':[[73,74],[123]]},'blink'),
                       ({'blinks':[[200],[90]]},'blink'),({'cut':[0,38,53,146,207,248,280]},'shots'),
                       ({'variant':[0,-1,0]},'variant'),({'strength':float('nan')},'expression'),
                       ({'place':'x\ny'},'set'),({'actor':None},'fields')]:
        refuse(lambda:compose(dict(good,**fields)),msg)
    specs,cam,l,r,cue=m.compile_score(nex,good)
    assert (cam[:,1]==np.repeat([0,1,2,1,2,1],np.diff(good['cut']))).all()
    assert cue['accent']==54 and len(cue['pan'])==len(cue['power'])==280
    assert cam[:,6].argmin()>cam[:,5].argmax() and cam[:,6].min()<cam[:,6].max()
    for s,track,k,peaks in ((1,l,54,good['blinks'][0]),(-1,r,97,good['blinks'][1])):
        assert track[k+3,0]==0 and s*track[k+4,0]>0 and track[k+6,7]==0 and s*track[k+7,7]>0
        assert np.flatnonzero(track[:,8]==1).tolist()==peaks
        assert np.all(track[np.array(peaks)+5,8]==0)
        assert np.max(s*track[:,7])>13
    for row in (l[181],r[213]):
        R=rotation(row[7],row[10],row[11])
        assert np.allclose(R.T@R,np.eye(3),atol=2e-7) and abs(np.linalg.det(R)-1)<2e-7
        assert np.sign((R@np.array([0,0,1]))[0])==np.sign(row[7])
    for job in (good,bye):
        _,cam,l,r,_=m.compile_score(nex,job)
        for k,c in enumerate(cam):
            rays(c,int(c[1]),(None,l,r)[int(c[1])][k] if c[1] else None)
    assert l[279,7]<0 and r[247,7]>0
    with tempfile.TemporaryDirectory() as temp:
        a=SimpleNamespace(out=Path(temp)/'resume',resume=False)
        p=m.checkpoint(a,good,[0])
        f=a.out/'frame_000.png'
        f.write_bytes(b'frame')
        p['frames'].append(dict(tick=0,sha256=m.digest(f)))
        m.publish(a.out/'progress.json',p)
        a.resume=True
        assert m.checkpoint(a,good,[0])==p
        refuse(lambda:m.checkpoint(a,bye,[0]),'changed resume')
        refuse(lambda:m.checkpoint(a,good,[1]),'order')
        f.write_bytes(b'tampered')
        refuse(lambda:m.checkpoint(a,good,[0]),'changed frame')
        a.cache=Path(temp)/'missing'
        a.replay=True
        refuse(lambda:m.verified_plate(a,specs[0]),'missing plate')
        assert not a.cache.exists()
    print('PASS directions, variations, geometry, two gaze leads, timing, projection bounds and refusals')


def probe(file):
    raw=subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',file])
    v,a=json.loads(raw)['streams']
    assert (v['codec_name'],int(v['nb_read_frames']),v['r_frame_rate'],v['width'],v['height'])==(
        'h264',280,'20/1',704,396)
    assert (a['codec_name'],int(a['sample_rate']),a['channels'])==('aac',48000,2)
    assert float(v['duration'])==float(a['duration'])==14.


def transfer(nex,root,use_probe):
    from encounter_measure import measure, obs
    from agent.edge import contour
    pier=root/'pier'
    final=root/'final'
    original=m.manifest(pier/'result.json')
    changed=m.manifest(final/'result.json')
    result=m.manifest(root/'edge/result.json')
    assert result['source']==m.digest(m.HERE/'agent/edge.py')
    assert changed['source']==m.digest(m.HERE/'agent/conform.py')
    assert changed['edge']==m.digest(root/'edge/result.json') and result['role']==changed['role']==1
    assert changed['parent']==m.digest(pier/'result.json')
    assert original['identity']['sources']==m.sources()
    job=m.program(nex,'Luz y Nai se despiden en el muelle seco con cuerdas')
    specs,cam,_,_,cue=m.compile_score(nex,job)
    assert original['identity']['job']==job and not cue['rail'] and not cue['rain']
    assert original['runs'][0]['unet']==60 and changed['unet']==0
    assert original['audio']['stems']==changed['audio']['stems']
    for i,name in enumerate(('ferry','luz','reverse')):
        path=root/name/'plate.json'
        doc=m.manifest(path)
        assert doc['source']==versions() and doc['spec']==specs[i]
        assert doc['png']==m.digest(path.with_suffix('.png'))
        assert doc['weights']==WEIGHTS
        if name=='reverse':
            assert doc['info']['actor']==m.manifest(root/'nai/plate.json')['info']['actor']
    base=m.manifest(root/'luz/plate.json')
    assert result['job']==base['spec']['job'] and result['parent']==m.digest(root/'luz/plate.json')
    assert result['actor']==base['info']['actor'] and result['png']==m.digest(root/'edge/plate.png')
    source=m.CAST/'study/stages/luz/3/actor/subject.png'
    with Image.open(source) as im:
        assert contour(np.asarray(im),base['info'])==result['support']
    refuse(lambda:contour(np.zeros((512,512,3),'uint8'),base['info']),'cool ground')
    mask=pad(matte(nex,result['support']),base['info']['offset'])
    assert int((mask==1).sum())==result['locked']==2322 and result['original']==base['locked']==1660
    assert fingerprint(mask)==result['mask']
    for folder,record in [(pier,original),(final,changed)]:
        assert record['exports']['film.mp4']==m.digest(folder/'film.mp4')
        assert m.manifest(folder/'cue.json')==cue
        assert [f['tick'] for f in record['frames']]==list(range(280))
        assert [f['role'] for f in record['frames']]==cam[:,1].tolist()
        assert all(f['minimum']>.12 and f['residual']<.06 for f in record['frames'])
        if use_probe:
            probe(folder/'film.mp4')
    assert all((a==b)==(a['role']!=1) for a,b in zip(original['frames'],changed['frames']))
    assert len(result['frames'])==10 and all(changed['frames'][f['tick']]==f for f in result['frames'])
    assert all(obs(root/'edge/obs.jsonl').values())
    for folder in (pier,final,root/'pier_control'):
        frames={f['tick']:f['sha256'] for f in m.manifest(folder/'result.json')['frames']}
        assert all(frames[int(p.stem[6:])]==m.digest(p) for p in folder.glob('frame_*.png'))
    metrics=measure(root,True)
    saved=m.manifest(root/'pier-metrics.json')
    for name in ('pier','final'):
        for kind in ('obs','decoded'):
            key=name+'_'+kind
            row=metrics[key]
            assert row['missing']==saved[key]['missing'] and len(row['missing'])<=.05*242
            assert row['expected']==242 and not row['unexpected']
            assert len(row['lids'])==8 and all(max(r)<1 for r in row['lids'].values())
            assert all(row['samples'][str(i)]['change'][0]<0 for i in (123,213))
            assert all(row['samples'][str(i)]['change'][0]>0 for i in (73,181,259))
            if kind=='obs':
                for k,value in row['samples'].items():
                    j=original['frames'][int(k)]['role']-1
                    assert value['matches'][j]>value['matches'][1-j]
    print('PASS new setting, reverse angle, preserved source, ten previews and 131 untouched frames')


def pictures(nex,root,use_probe):
    from encounter_measure import measure
    inventory={}
    for row in (root/'SHA256SUMS').read_text().splitlines():
        sha,key=row.split('  ',1)
        assert key not in inventory and not Path(key).is_absolute() and '..' not in Path(key).parts
        assert not (root/key).is_symlink() and m.digest(root/key)==sha
        inventory[key]=sha
    assert set(inventory)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
                            and p!=root/'SHA256SUMS'}
    jobs=expand(nex,BATCH)
    docs={key:m.manifest(root/key/'result.json') for key in
          ('reunion','goodbye','neutral','alternative','direct','english')}
    first=docs['reunion']
    for name,doc in docs.items():
        ident=doc['identity']
        assert ident['sources']==m.sources() and ident['job']==jobs[int(name=='goodbye')]
        assert doc['plan']['max_unet']==0 and all(r['unet']==0 for r in doc['runs'])
        for file in (root/name).glob('frame_*.png'):
            tick=int(file.stem[6:])
            assert {f['tick']:f['sha256'] for f in doc['frames']}[tick]==m.digest(file)
            with Image.open(file) as im:
                assert im.size==(704,396) and im.mode=='RGB'
    for name in ('reunion','goodbye'):
        doc=docs[name]
        assert doc['exports']['film.mp4']==m.digest(root/name/'film.mp4')
        if use_probe:
            probe(root/name/'film.mp4')
        specs,cam,l,r,cue=m.compile_score(nex,doc['identity']['job'])
        assert m.manifest(root/name/'cue.json')==cue and doc['audio']['accent_sample']==54*2400
        assert [f['tick'] for f in doc['frames']]==list(range(280))
        assert len(set(f['sha256'] for f in doc['frames']))==280
        assert [f['role'] for f in doc['frames']]==cam[:,1].tolist()
        assert all(f['minimum']>.12 and f['residual']<.06 for f in doc['frames'])
        for i,location in enumerate(('rail','nai','eli')):
            path=root/location/'plate.json'
            plate=m.manifest(path)
            assert plate['spec']==specs[i] and plate['weights']==WEIGHTS and plate['source']==versions()
            assert plate['png']==m.digest(path.with_suffix('.png'))
            meta=dict(info=plate['info'],locked=plate['locked'],plate=m.digest(path),response=None)
            assert doc['identity']['inputs'][i]==m.content(meta)
            if not i:
                continue
            info=plate['info']
            mask=pad(matte(nex,info['support']),info['offset'])
            assert fingerprint(mask)==plate['mask'] and int((mask==1).sum())==plate['locked']
            head=Portrait(info,mask)
            track=l if i==1 else r
            for k in ([73,181,259,279] if i==1 else [123,213,247]):
                x,y=rays(cam[k],i,track[k])
                uv,normal,surface,det,err=head.inverse(track[k],x-head.offset,y)
                assert np.isfinite(uv).all() and np.isfinite(normal).all() and np.isfinite(surface).all()
                assert det>.12 and err<.06
    assert first['frames']==docs['english']['frames'] and first['exports']==docs['english']['exports']
    assert first['identity']==docs['english']['identity'] and first['audio']['stems']==docs['english']['audio']['stems']
    assert len(docs['direct']['frames'])==31
    assert all(f==first['frames'][f['tick']] for f in docs['direct']['frames'])
    paused=m.manifest(root/'paused.json')
    assert first['frames'][:73]==paused['frames'] and first['identity']==paused['identity']
    assert [r['count'] for r in first['runs']]==[73,207]
    assert docs['goodbye']['frames'][:73]==paused['frames']
    assert docs['goodbye']['frames'][73]!=first['frames'][73]
    for name in ('edits','score'):
        summary=m.manifest(root/name/'batch.json')
        assert summary['jobs']==list(map(m.content,jobs)) and summary['max_unet']==0
    for i,job in enumerate(jobs):
        still=m.manifest(root/'edits'/str(i)/'result.json')
        audio=m.manifest(root/'score'/str(i)/'result.json')
        assert still['identity']['job']==job and audio['job']==m.content(job)
        if i<2:
            full=docs[('reunion','goodbye')[i]]
            assert all(f==full['frames'][f['tick']] for f in still['frames'])
            assert audio['audio']['stems']==full['audio']['stems']
        else:
            assert audio['audio']['stems']['music']!=first['audio']['stems']['music']
            assert all(f!=first['frames'][f['tick']] for f in still['frames'])
    metrics=measure(root)
    recorded=m.manifest(root/'measures.json')
    for name in ('reunion','goodbye'):
        for kind in ('obs','decoded'):
            key=name+'_'+kind
            row=metrics[key]
            assert row['expected']==242 and len(row['missing'])<=.05*242 and not row['unexpected']
            assert row['missing']==recorded[key]['missing']
            assert len(row['lids'])==8 and all(max(r)<1 for r in row['lids'].values())
            samples=row['samples']
            assert all(samples[str(k)]['change'][0]>0 for k in (73,181,259))
            assert all(samples[str(k)]['change'][0]<0 for k in (123,213))
            if kind=='obs':
                for k,z in samples.items():
                    scores=z['matches']
                    actor=docs[name]['frames'][int(k)]['role']-1
                    assert scores[actor]>scores[1-actor] and np.allclose(
                        scores,recorded[key]['samples'][k]['matches'],atol=1e-6,rtol=0)
    for key in ('181','213','259'):
        assert metrics['reunion_obs']['samples'][key]['change'][1]>metrics['goodbye_obs']['samples'][key]['change'][1]
    cpu=m.manifest(root/'linux/reunion/cpu.json')
    delta=m.manifest(root/'linux/compare.json')
    assert len(cpu['frames'])==len(delta['results'])==280
    assert delta['stems']==cpu['audio']['stems']==first['audio']['stems']
    assert delta['maximum']==max(f[3] for f in delta['results'])==1
    assert delta['absolute']==delta['different']==sum(f[1] for f in delta['results'])==2658
    assert delta['absolute']==sum(f[2] for f in delta['results'])
    transfer(nex,root,use_probe)
    print('PASS',len(inventory),'evidence files, pause, English replay, 31 seeks, audio, geometry and saved observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--study',action='store_true')
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    if not __debug__:
        raise SystemExit('enable assertions')
    contracts(args.nex)
    if args.study or args.probe:
        pictures(args.nex,m.HERE/'study',args.probe)
