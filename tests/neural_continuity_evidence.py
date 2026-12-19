"""Offline verification of deposited crops, receipts and paired generations, without weights."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from attention import score
from cut_review import lower,place,specular
from portrait_cast import manifest
from portrait_review import locate
from recast import fingerprint,matte,move
from render import digest
from weather import binding

ROOT = HERE/'continuity-study'


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-7)


def check_scene(nex,report):
    for name,free,actor,edge in [('port','port-free','close1721',np.s_[60:350,:48]),
                                 ('night','night-free','close1721',np.s_[60:350,:48]),
                                 ('books','stacks-free','cedar',np.s_[20:290,400:480])]:
        base = ROOT/actor
        assert digest(base/'subject.png')==manifest(base/'actor.json')['image_sha256']
        data = place(base,ROOT/free,ROOT/name,edge)
        for key,measures in data.items():
            for field,value in measures.items():
                close(value,report[name][key][field])
        assert data['conditioned']['landmark_error']<data['free']['landmark_error']
        assert data['conditioned']['texture_r']>data['free']['texture_r']
        assert data['conditioned']['edge_mae']>30
        for folder in [free,name]:
            doc = manifest(ROOT/folder/'scene.json')
            assert all(digest(HERE/file)==h for file,h in doc['source'].items())
            spec = doc['spec']
            w = move(matte(nex,spec),spec['shift'])
            if doc['free']:
                w.fill(0)
            assert doc['mask']==fingerprint(w) and doc['locked']==int((w==1).sum())
        print('PASS matched job, seed, noise, scene mask, landmark error and texture',name)


def eyes(patches,gaze):
    for actor in ['iris','sol','cedar']:
        folders = [ROOT/(actor+'-'+tag) for tag in ['key','flip','flat','dry']]
        lit,flip,flat,dry = [manifest(f/'take.json')['inputs'] for f in folders]
        assert flat==dry==dict(lit,dry=True) and flip==dict(lit,light=[.56,-.38])
        obs = manifest(folders[0]/'observed.json')
        for i,(name,(cx,cy,r,h,_)) in enumerate(zip(['leftEye','rightEye'],lit['rig']['eyes'])):
            records = gaze[actor][name]
            assert [e['tick'] for e in records]==[0,16,42]
            for row in records:
                k = row['tick']
                a,b,c = [patches[f'{f.name}-{k}-{i}'].astype('f') for f in folders[:3]]
                def centre(img):
                    offset = np.array([round(cx)-56,round(cy)-24])
                    return specular(c,img,cx-offset[0],cy-offset[1],r,h)+offset
                close(centre(a),row['glint'])
                close(centre(b),row['reversed'])
                close(lower(obs[str(k)][name]),row['lower'])
                assert row['reversed'][0]>row['glint'][0]
                raw = patches[f'{actor}-flat-0-{i}'].astype('f')
                close(locate(raw,c,56,24,round(.33*r),round(.49*h),round(.43*r),3)[0],
                      row['texture_dx'])
            normal,left,right = records
            assert left['glint'][0]<normal['glint'][0]<right['glint'][0]
            assert left['texture_dx']<0<right['texture_dx']
            assert right['glint'][0]-left['glint'][0]<right['texture_dx']-left['texture_dx']
        print('PASS observed reflection, lower lid and iris texture on both sides',actor)


def hair(patches,air):
    values = []
    for k in range(65):
        src,dst = [patches[f'{key}-{k}-strand'].astype('f') for key in ['sol-key','air']]
        values.append([locate(a,b,23,11,8,8,15,3)[0] for a,b in zip(src,dst)])
    d = np.array(values)
    close(d,np.array(air['samples'])[:,1:4])
    close(np.abs(d).max(0),air['peak'][:3])
    root,mid,tip = air['peak'][:3]
    corr = [np.corrcoef(d[5:54,1],d[5+k:54+k,2])[0,1] for k in range(-5,6)]
    close(corr,air['correlations'])
    assert 0<=root<mid<tip and np.argmax(corr)-5==air['lag']
    assert dict(manifest(ROOT/'sol-key/take.json')['inputs'],wind=.94)==manifest(ROOT/'air/take.json')['inputs']
    print('PASS measured hair displacement at three points, 65 paired frames')


def film(nex,films):
    main = manifest(ROOT/'movie/completed.json')
    for place in ['garden','port','night','cedar-film']:
        folder = ROOT/place if place=='cedar-film' else ROOT/'movie'/place
        take = manifest(folder/'take.json')
        a,rows = take['inputs'],take['frames']
        assert len(rows)==161 and not take['preview'] and take['movie_sha256']
        assert [r['tick'] for r in rows]==list(range(161)) and rows[0]['sha256']==rows[-1]['sha256']
        assert all(digest(HERE/f)==h for f,h in a['source'].items())
        binding(a['rig'],a['style'],a['shift'])
        np.testing.assert_allclose(score(nex,a['score']),[r['controls'] for r in rows],rtol=0,atol=1e-12)
        actor,lids = ('cedar','cedar-lids') if place=='cedar-film' else ('close1721','sol-lids')
        assert a['actor']==digest(ROOT/actor/'actor.json') and a['pose']==digest(ROOT/lids/'pose.json')
        assert manifest(ROOT/lids/'pose.json')['keys_sha256']==a['actor']
        assert a['scene']==(None if place=='garden' else digest(ROOT/('books' if place=='cedar-film' else place)/'scene.json'))
        assert len(films[place]['samples'])==161 and not films[place]['missing']
        if place!='cedar-film':
            assert main['receipts'][place]==digest(folder/'take.json')
            replay = manifest(ROOT/'replay'/place/'take.json')
            assert replay['inputs']==a and replay['preview']
            assert [r['tick'] for r in replay['frames']]==[0,12,39,55,80,101,119,140,160]
            for r in replay['frames']:
                assert r==rows[r['tick']]
        if place in ('port','cedar-film'):
            dry = manifest(ROOT/('black' if place=='port' else 'gray')/'take.json')
            assert dict(a,dry=True)==dry['inputs']
            assert digest(folder/'frame_039.png')==rows[39]['sha256']
            for k in a['score']['blinks']:
                assert next(r for r in dry['frames'] if r['tick']==k)==rows[k]
    print('PASS 4 x 161 timing receipts, 27 exact replay samples and 6 closed-lid pairs')


def linux():
    stats = manifest(ROOT/'linux/comparison.json')
    cpu = manifest(ROOT/'linux/port/scene.json')
    metal = manifest(ROOT/'port/scene.json')
    assert cpu['backend']=='cpu' and metal['backend']=='metal'
    assert all(cpu[k]==metal[k] for k in ('actor','spec','noise','mask','weights','locked','unet'))
    clip = manifest(ROOT/'linux/clip/take.json')
    ref = manifest(ROOT/'movie/port/take.json')
    assert clip['inputs']['scene']==digest(ROOT/'linux/port/scene.json')
    assert all(clip['inputs'][k]==ref['inputs'][k] for k in ('actor','pose','style','score','light','wind'))
    samples = stats['samples']
    assert [r['tick'] for r in samples]==[r['tick'] for r in clip['frames']]==[0,12,39,55,80,101,119,140,160]
    for s,r in zip(samples,clip['frames']):
        assert s['cpu']==r['sha256'] and s['metal']==ref['frames'][s['tick']]['sha256']
    close(stats['mean'],np.mean([r['mae'] for r in samples]))
    for first,second,data in [('port/scene.png','linux/port/scene.png',stats['still']),
                             ('movie/port/frame_039.png','linux/clip/frame_039.png',samples[2])]:
        assert digest(ROOT/first)==data['metal'] and digest(ROOT/second)==data['cpu']
        a,b = [np.asarray(Image.open(ROOT/f),dtype='f') for f in (first,second)]
        close(abs(a-b).mean(dtype='d'),data['mae'])
        assert abs(a-b).max()==data['peak']
    print('PASS Linux ARM64 versus Metal, two original PNG pairs and nine frame receipts')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--probe',action='store_true')
    args = p.parse_args()
    for row in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,rel = row.split('  ')
        path = (ROOT/rel).resolve()
        assert ROOT in path.parents and digest(path)==sha,rel
    doc = manifest(ROOT/'assessment.json')
    check_scene(args.nex,doc['places'])
    with np.load(ROOT/'luma.npz',allow_pickle=False) as patches:
        eyes(patches,doc['gaze'])
        hair(patches,doc['air'])
    film(args.nex,doc['films'])
    linux()
    if args.probe:
        for name,w,h,fps,n in [('Sol',512,512,20,480),('Cedar',512,512,20,160),
                                ('Cabello',800,720,16,65),('Ojos',1200,666,16,65)]:
            stream = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames',
                '-select_streams','v:0','-of','json','-show_streams',str(ROOT/(name+'.mp4'))]))['streams'][0]
            assert (stream['width'],stream['height'],stream['r_frame_rate'],stream['nb_read_frames'])==(
                w,h,f'{fps}/1',str(n))
        print('PASS 770 video frames decoded by ffprobe')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
