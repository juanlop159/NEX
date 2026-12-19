"""Replay plans and reported statistics. With --render also check every fresh plate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from blink import timing
from depth_keys import read_spec,schedule
from motion import encode_movie
from parallax import plan,validate
from render import digest
from train_latent import sequence

STUDY = HERE/'parallax-study'


def read(path):
    return json.loads(path.read_bytes())


def sources(items):
    assert items
    for name,h in items.items():
        assert Path(name).name==name and digest(HERE/name)==h


def check(nex,keys,take):
    data = read(keys)
    r = read(take)
    spec = data['identity']['job']
    job = r['job']
    sources(data['identity']['source_sha256'])
    sources(r['source_sha256'])
    assert digest(keys)==r['keys_sha256'] and r['version']=='nex-parallax/2' and not r['preview']
    assert spec==dict(job,object=spec['object'],guide=spec['guide'])
    assert validate(job)==sum(x['calls'] for x in data['runs'])
    assert [(f['file'],f['tick'],f['calls']) for f in data['records']]==[
           (name+'.f32',k,c) for name,k,c in schedule(spec)]
    track = plan(nex,job)
    assert len(track)==len(r['frames'])==r['decoder_calls']-1
    assert r['unet_calls']==0 and len(set(x['sha256'] for x in r['frames']))>len(track)//2
    for k,row in enumerate(r['frames']):
        assert row['file']==f'frame_{k:03d}.png' and row['key']==(k%job['stride']==0)
        assert row['tick']==k and row['projection']['error_px']<.02 and row['projection']['min_area']>.15
        assert max(abs(v-row['plan'][key]) for key,v in track[k].items())<1e-9
    return r


def fresh(nex,path):
    root = path/'render'
    r = check(nex,path/'keys/keys.json',root/'receipt.json')
    seq = sequence(path/'keys',nex)
    assert digest(root/'motion.avi')==r['movie_sha256']
    with tempfile.TemporaryDirectory() as tmp:
        for k,row in enumerate(r['frames']):
            file = row['file']
            assert digest(root/file)==row['sha256']
            assert hashlib.sha256(seq.latent(k,nex).astype('<f4').tobytes()).hexdigest()==row['latent']
            for channel in ('clean','opacity'):
                a = np.asarray(Image.open(root/channel/file))
                assert hashlib.sha256(a.tobytes()).hexdigest()==row[channel]
            os.symlink((root/file).resolve(),Path(tmp)/file)
        encode_movie(nex,Path(tmp),r['job']['fps'],len(r['frames']))
        assert digest(Path(tmp)/'motion.avi')==r['movie_sha256']
    print('PASS all latents, clean and opacity planes, composed PNGs and exact NEX AVI replay',len(r['frames']))


def study(nex):
    for line in (STUDY/'SHA256SUMS').read_text().splitlines():
        expected,rel = line.split('  ',1)
        assert digest(STUDY/rel)==expected,rel
    shots = {}
    for name in ['iris','sienna','linux-dec']:
        d = STUDY/name
        keys = read(d/'keys.json')
        preset = 'iris-cpu' if name=='linux-dec' else name
        assert keys['identity']['job']==read_spec(HERE/f'shots/{preset}.json')
        take = shots[name] = check(nex,d/'keys.json',d/'receipt.json')
        for file in d.glob('frame_*.png'):
            assert digest(file)==take['frames'][int(file.stem[-3:])]['sha256']
        if name=='linux-dec':
            assert digest(d/'motion.avi')==take['movie_sha256']
            assert take['movie_sha256'] in (d/'linux-wrapper.log').read_text()
            continue
        control = check(nex,d/'keys.json',d/'control.json')
        assert control['job']==dict(take['job'],guide=0) and digest(d/'control.png')==control['frames'][-1]['sha256']
        for a,b in zip(take['frames'],control['frames']):
            assert all(a[k]==b[k] for k in ('latent','plan','opacity'))
        review = read(d/'review.json')
        for result in review.values():
            s,rows = result['summary'],result['detail']
            assert s['frames']==len(rows)==len(take['frames'])
            assert abs(np.mean([x['error'] for x in rows[1:]])-s['patch_mae'])<1e-9
            assert s['obscured']==sum(max(x['coverage'])>.5 for x in rows)>0
            for key in ('clean_px','composed_px'):
                obs = [x[key] for x in rows if x[key] is not None]
                assert s[key]['count']==len(obs) and abs(np.mean(obs)-s[key]['mean'])<1e-9
        a,b = (review[tag]['summary'] for tag in ('memory','control'))
        assert a['patch_mae']<b['patch_mae'] and a['clean_px']['mean']<b['clean_px']['mean']
        print('PASS matched memory experiment',name,a['frames'],a['obscured'])
    pre = {name:h for h,name in (line.split('  ') for line in (STUDY/'prefix.sha256').read_text().splitlines())}
    original = read(STUDY/'iris/keys.json')
    assert pre=={x['file']:x['sha256'] for x in original['records'][:5]}
    assert [x['reused'] for x in original['runs']]==[0,5]
    d = STUDY/'blink'
    blink,pose = read(d/'blink.json'),read(d/'pose.json')
    sources(blink['source'])
    assert digest(HERE/'eyepose.py')==pose['source_sha256']
    assert digest(d/'pose.json')==blink['pose_sha256'] and digest(d/'closed.png')==pose['image_sha256']
    assert digest(STUDY/'iris/receipt.json')==blink['take_sha256']
    assert pose['job']==read(HERE/'stages/blink.json') and pose['keys_sha256']==shots['iris']['keys_sha256']
    rates = timing(nex,len(blink['frames']),16,pose['job']['peaks'])
    assert len(rates)==129 and blink['changed_passes']==np.count_nonzero(rates)==10
    for i,(x,y) in enumerate(zip(blink['frames'],shots['iris']['frames'])):
        assert abs(x['amount']-rates[i])<1e-9
        assert x['tick']==i and (x['sha256']==y['sha256'])==(rates[i]==0)
        if (d/x['file']).exists():
            assert digest(d/x['file'])==x['sha256']
    fit,score = read(STUDY/'fit.json'),read(STUDY/'score.json')
    assert fit==read(STUDY/'refit.json') and fit['model_sha256']==score['model_sha256']==digest(HERE/'latent_mix.json')
    assert fit['keys_sha256']==shots['iris']['keys_sha256']!=score['keys_sha256']==shots['sienna']['keys_sha256']
    assert [r['tick'] for r in score['frames']]==[4*i+1+i%3 for i in range(24)]
    for row in score['frames']:
        test = shots['sienna']['frames'][row['tick']]
        assert not test['key'] and test['latent']==row['latent']
    for name,res in score['summary'].items():
        for k,v in res.items():
            assert abs(v-np.mean([r['scores'][name][k] for r in score['frames']]))<1e-12
    print('PASS 5 resumed files, 119 untouched frames, 10 eyelid edits, 24 independently diffused targets')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--render',type=Path)
    a = p.parse_args()
    if a.render:
        fresh(a.nex,a.render)
    else:
        study(a.nex)
