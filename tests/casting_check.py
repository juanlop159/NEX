"""Replay the casting archive without weights. Optional OpenCV and FFprobe checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/casting'))
from take import arguments, sources, HERE
from fit import boxes, fit, Reject, NEURAL, solve, garment
from focus import sample
from casting_prompt import candidate
from production import lids, location
from shoot import timeline
from nocturne_review import facial, match, rgb, texture
from portrait_cast import manifest
from portrait_review import height, observations
from recast import matte, fingerprint
from render import digest
from stages import stage

STUDY = HERE/'study'
KEYS = ('leftEye','rightEye','outerLips')


def refuse(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
        return
    raise AssertionError('expected refusal: '+message)


def negatives(nex, detector):
    cmd = ['nai','--nex',str(nex)]
    for bad,msg in [(['--turn','nan'],'turn'),(['--preview','160'],'preview'),
                    (['--seed','0'],'seed'),(['--place','\n'],'location')]:
        refuse(lambda:arguments(cmd+bad),msg)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        png = d/'subject.png'
        Image.new('RGB',(512,512),'gray').save(png)
        if detector:
            refuse(lambda:boxes(png),'no frontal face')
            refuse(lambda:boxes(ROOT/'tools/soundstage/study/film/frame_020.png'),'no frontal face')
            # Isolate the decision on competing high-vote faces from the detector.
            class Two:
                def empty(self):
                    return False
                def detectMultiScale2(self, *args, **kwargs):
                    return [(20,70,195,195),(292,90,190,190)], [60,45]
            with patch('cv2.CascadeClassifier',return_value=Two()):
                refuse(lambda:boxes(png),'multiple faces')
        refuse(lambda:solve(nex,png,dict(face=[250,230,220,34],eyes=[])),'no eye pair')
        # A linear field has an exact bilinear oracle, independent of SD or a VAE.
        y,x = np.indices((64,64))
        np.stack((x,y,x+y,x-y),axis=-1).astype('<f4').tofile(d/'subject.f32')
        (u,v,w),z = sample(nex,d,[129.,170.,194])
        X = np.clip((u+(x+.5)*w/64)/8-.5,0,63)
        Y = np.clip((v+(y+.5)*w/64)/8-.5,0,63)
        np.testing.assert_allclose(z[0],np.stack((X,Y,X+Y,X-Y),axis=-1),rtol=0,atol=4e-6)
        # Replay cannot silently fall through to inference or accept changed pixels.
        a = SimpleNamespace(nex=nex, backend='metal', replay=True, assets=d, log=[])
        refuse(lambda:stage(a,d/'missing',NEURAL/'portrait_cast.py'), 'missing stage')
        doc = manifest(STUDY/'stages/nai/0/actor/actor.json')
        doc.update(nex_sha256=digest(nex))
        (d/'actor.json').write_text(json.dumps(doc))
        refuse(lambda:stage(a,d,NEURAL/'portrait_cast.py',doc['job']), 'different stage')


def media(path):
    data = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
                          '-of','json',str(path)]))
    v,a = data['streams']
    assert (v['codec_name'],v['width'],v['height'],v['nb_read_frames'],v['avg_frame_rate'])==(
            'h264',512,512,'160','20/1')
    assert (a['codec_name'],a['sample_rate'],a['channels'])==('aac','48000',2)
    assert float(v['duration'])==float(a['duration'])==8


def alignment(rig,face):
    observed = np.stack([np.mean(face[key],axis=0)*512 for key in KEYS])
    scale = np.linalg.norm(observed[0]-observed[1])
    guessed = np.array([p[:2] for p in rig['eyes']+[rig['mouth']]])
    return np.linalg.norm(observed-guessed,axis=1)/scale


def check(args,name):
    root = STUDY/name
    record = manifest(root/'take.json')
    cfg = manifest(root/'production.json')
    assert digest(root/'production.json')==record['production'] and record['sources']==sources()
    plan = record['plan']
    assert record['unet']==sum(s['unet'] for s in record['stages'] if not s['cached'])
    cache = STUDY/'stages'/('eli' if name=='port' else name)
    for s in record['stages']:
        d = cache/s['stage']
        assert digest(next(d.glob('*.json')))==s['receipt'] and digest(next(d.glob('*.png')))==s['image']
    actor, pose, scene = [cache/s['stage'] for s in record['stages'][-3:]]
    job = manifest(actor/'actor.json')['job']
    assert job==candidate(plan['subject'],plan['seed'],int(actor.parent.name))
    assert record['parent']==digest(actor/'actor.json')==manifest(pose/'pose.json')['keys_sha256']
    scene_doc = manifest(scene/'scene.json')
    assert record['parent']==scene_doc['actor'] and not scene_doc['free']
    f = cfg['fit']
    file = actor/'subject.png'
    if args.detector:
        assert boxes(file)==f['boxes'], 'different observer proposals'
    found = fit(args.nex,file,job,plan['subject'],f['boxes'])
    assert found['subject']==f['subject'] and found['wardrobe']==f['wardrobe']
    np.testing.assert_allclose(np.concatenate(found['measured']),np.concatenate(f['measured']),
                               rtol=0,atol=1e-10)
    assert lids(found['rig'],plan['subject'],plan['blink'])==cfg['pose']==manifest(pose/'pose.json')['job']
    loc = location(found,plan['subject'],plan['place'],plan['seed']+700,
                   not plan['wardrobe'],plan['setting'])
    assert loc==cfg['scene']==scene_doc['spec'] and fingerprint(matte(args.nex,loc))==scene_doc['mask']
    assert garment(scene/'scene.png',f['rig'],plan['subject'])==cfg['wardrobe_after']
    spec, rows, signals, cue = timeline(SimpleNamespace(nex=args.nex,**plan))
    assert record['timing']==spec and len(record['frames'])==160 and cue['accent']*2400==record['audio']['accent_sample']
    assert [r['tick'] for r in record['frames']]==list(range(160))
    assert min(r['step'] for r in record['frames'])>.12
    for key,data in [('controls',rows),('signal',signals)]:
        np.testing.assert_allclose([r[key] for r in record['frames']],data[:-1],rtol=0,atol=1e-12)
    shortcut = manifest(root/'agent/take.json')
    assert shortcut['unet']==0 and len(shortcut['frames'])==3
    assert all(record['frames'][r['tick']]==r for r in shortcut['frames'])
    direct = manifest(root/'direct/take.json')
    assert direct['frames'] and all(record['frames'][r['tick']]==r for r in direct['frames'])
    assert digest(root/'film.mp4')==record['exports']['film.mp4']
    if args.probe:
        media(root/'film.mp4')
    facts = [json.loads(x) for x in (root/'keys.jsonl').read_text().splitlines()]
    assert [e['file'] for e in facts]==['subject.png','closed.png','scene.png']
    reference,closed,background = [e['faces'][0] for e in facts]
    obs = observations(root)
    assert set(obs)==set(range(160))
    err = alignment(found['rig'],reference)
    fixed = alignment(manifest(NEURAL/'portraits/sol-rig.json'),reference)
    shut = np.array([height(closed,key)/height(reference,key) for key in KEYS[:2]])
    assert err[:2].max()<.1 and err[2]<.15 and max(shut)<1, (name,err,shut)
    for t in spec['blinks']:
        assert all(height(obs[t],key)<height(obs[0],key) for key in KEYS[:2])
    photos = {}
    for k in (0,32,54):
        frame = root/f'frame_{k:03d}.png'
        assert digest(frame)==record['frames'][k]['sha256']
        photos[k] = texture(rgb(frame),obs[k])
    original = texture(rgb(file),reference)
    print(name,'eyes/mouth',err.round(4),'Sol',fixed.round(4),'lid ratios',shut.round(3),
          'tracked',sum(f is not None for f in obs.values()),'direct',len(direct['frames']),
          'nose dx',round(facial(obs[32])['offset_px']-facial(obs[0])['offset_px'],2),
          'cheek correlation', [round(match(original,img),3) for img in photos.values()])
    return photos


def main(a):
    assert __debug__
    inventory = {}
    for line in (STUDY/'SHA256SUMS').read_text().splitlines():
        sha,key = line.split('  ',1)
        f = STUDY/key
        assert key not in inventory and not f.is_symlink() and f.resolve().is_relative_to(STUDY)
        assert digest(f)==sha, key
        inventory[key] = sha
    assert set(inventory)=={str(p.relative_to(STUDY)) for p in STUDY.rglob('*')
            if p.is_file() and p.name not in ('.DS_Store','SHA256SUMS')}
    negatives(a.nex,a.detector)
    data = {k:check(a,k) for k in ('nai','luz','eli','port')}
    assert manifest(STUDY/'eli/take.json')['parent']==manifest(STUDY/'port/take.json')['parent']
    for group in ('port','nai','luz'):
        print('Eli vs',group,[round(match(data['eli'][t],data[group][t]),3) for t in (0,32,54)])
    last = STUDY/'harbour'
    trim = manifest(last/'trim.json')
    cfg = manifest(last/'production.json')
    prev = manifest(STUDY/'port/take.json')
    assert trim['base']==digest(STUDY/'port/take.json') and trim['source']==digest(HERE/'edges/trim.py')
    assert trim['parent']==prev['parent'] and trim['audio']['stems']==prev['audio']['stems']
    assert trim['exports']['film.mp4']==digest(last/'film.mp4')
    assert len(trim['frames'])==160 and trim['unet']==0
    for pilot in manifest(STUDY/'pilots/edge6/trim.json')['frames']:
        assert pilot==trim['frames'][pilot['tick']]
    if a.probe:
        media(last/'film.mp4')
    if a.detector:
        from edges.trim import outline
        actor = STUDY/'stages/eli/0/actor/subject.png'
        original = manifest(STUDY/'port/production.json')['scene']['outline']
        expected = outline(actor,cfg['fit']['rig'],original,trim['cap'])
        assert expected==cfg['scene']['outline']
    obs = observations(last)
    assert len(obs)==160
    for k in (0,32,54):
        assert digest(last/f'frame_{k:03d}.png')==trim['frames'][k]['sha256']
    for t in trim['timing']['blinks']:
        assert all(height(obs[t],key)<height(obs[0],key) for key in KEYS[:2])
    print('Eli vs harbour', [round(match(data['eli'][t],texture(rgb(last/f'frame_{t:03d}.png'),obs[t])),3)
                              for t in (0,32,54)],'tracked',sum(f is not None for f in obs.values()))
    cpu = manifest(STUDY/'linux/decoder.json')
    delta = manifest(STUDY/'linux/comparison.json')
    reference = manifest(STUDY/'nai/take.json')
    assert cpu['source']==digest(STUDY/'nai/take.json') and cpu['backend']=='cpu'
    assert cpu['audio']['stems']==reference['audio']['stems']
    assert len(cpu['frames'])==len(delta['results'])==len(reference['frames'])
    assert delta['max']==max(x[0] for x in delta['results'])==1
    assert delta['different']==sum(x[2] for x in delta['results'])==1663
    rejected = manifest(STUDY/'daro/rejected.json')
    assert sum('rejected' in s for s in rejected['stages'])==4
    print('PASS',len(inventory),'files, NEX fit, crop, scene, optics timeline, replay and negative cases')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--detector',action='store_true')
    p.add_argument('--probe',action='store_true')
    main(p.parse_args())
