"""Verify the retained NEX gaze study and remeasure the fixed-camera PNG pairs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from attention import register,score
from conduct import expand
from portrait_cast import manifest
from portrait_review import height,locate
from render import digest

ROOT = HERE/'attention-study'


def still(folder,mode,tick):
    file = folder/f'{mode}-{tick}.png'
    ref = manifest(folder/(mode+'.json'))
    assert digest(file)==next(r['sha256'] for r in ref['frames'] if r['tick']==tick)
    with Image.open(file) as img:
        assert img.size==(512,512)
        return np.asarray(img.convert('L'),dtype='f')


def fixed(folder):
    stats = manifest(folder/'fixed.json')
    originals,edited = [manifest(folder/(mode+'.json')) for mode in ('lips','both')]
    assert originals['inputs']['mouth_only'] and not edited['inputs']['mouth_only']
    assert dict(originals['inputs'],mouth_only=False)==edited['inputs']
    assert originals['inputs']['score']==manifest(HERE/'performances/fixed.json')
    assert originals['frames'][0]['sha256']==edited['frames'][0]['sha256']
    assert originals['frames'][0]['sha256']==manifest(folder/'still.json')['frames'][0]['sha256']
    assert len(originals['frames'])==len(edited['frames'])==49
    assert all(a['controls']==b['controls'] and a['controls'][8]==0 for a,b in
               zip(originals['frames'],edited['frames']))
    neutral = still(folder,'lips',0)
    base = still(folder,'lips',24)
    final = still(folder,'both',24)
    rig = originals['inputs']['rig']
    obs = manifest(folder/'eyes.json')
    x,y,r,_ = rig['mouth']
    area = np.s_[int(y-.32*r):int(y+.32*r),int(x-r):int(x+r)]
    assert np.array_equal(base[area],final[area]) and stats['mouth_luma_mae']==0
    for side,name in enumerate(('leftEye','rightEye')):
        entry = stats['sides'][name]
        opening = np.asarray([[height(row,name) for row in obs[mode]] for mode in ('lips','both')]).mean(axis=1)
        np.testing.assert_allclose(entry['height_px'],opening,rtol=0,atol=1e-12)
        assert abs(entry['narrowing']-(1-opening[1]/opening[0]))<1e-12 and opening[1]<opening[0]
        cx,cy,w,h,_ = rig['eyes'][side]
        n = max(4,round(.32*w))
        m = round(.34*w)
        dx,dy = locate(base,final,cx+(2*side-1)*.32*w,cy+1.05*w,n,n,m,m)
        assert abs(entry['cheek_up_px']+dy)<1e-12 and dy<0
        shifts = [locate(neutral,still(folder,'still',tick),cx,cy,round(.32*w),
                         max(2,round(.5*h)),round(.42*w),3)[0] for tick in (16,42)]
        np.testing.assert_allclose(shifts,entry['gaze_dx_px'],rtol=0,atol=1e-12)
        assert shifts[0]<0<shifts[1]
    assert stats['achieved']
    replay = manifest(folder/'replay.json')
    movie = manifest(folder/'take.json')
    assert replay['preview'] and len(replay['frames'])==15 and replay['inputs']==movie['inputs']
    assert all(r==movie['frames'][r['tick']] for r in replay['frames'])
    registered = register(manifest(folder/'registration.json'),rig['job'])
    for key in ('eyes','nose','mouth'):
        np.testing.assert_allclose(registered[key],rig[key],atol=1e-12,rtol=0)
    print('PASS',folder.name,'fixed camera, eyes, cheek patches, unchanged mouth, gaze direction and 15 random access samples')


def probe(path,w,h,fps,n):
    q = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,r_frame_rate,nb_read_frames','-of','json',str(path)])
    s = json.loads(q)['streams'][0]
    assert (s['width'],s['height'],s['r_frame_rate'],int(s['nb_read_frames']))==(w,h,f'{fps}/1',n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--probe',action='store_true')
    a = p.parse_args()
    os.environ['NEX_NO_UPDATE']='1'
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,rel=line.split('  ',1)
        path=(ROOT/rel).resolve()
        assert ROOT in path.parents and digest(path)==h,rel
    direct = manifest(ROOT/'actuacion.json')
    other = manifest(ROOT/'derecha.json')
    for record in [direct,other]:
        data = expand(a.nex,record['score'])
        assert data.keys()==record.keys() and data['channels']==record['channels']
        assert data['clock_sha256']==record['clock_sha256']
        np.testing.assert_allclose(data['rows'],record['rows'],rtol=0,atol=1e-12)
    docs = {}
    for actor in ('iris','sienna','cedar','linux','derecha'):
        root = ROOT/actor
        doc = docs[actor] = manifest(root/'take.json')
        inputs = doc['inputs']
        rows = doc['frames']
        assert not doc['preview'] and doc['movie_sha256'] and len(rows)==321
        assert doc['version']=='nex-attention/1' and rows[0]['sha256']==rows[-1]['sha256']
        assert [r['tick'] for r in rows]==list(range(321))
        for key,h in inputs['source'].items():
            assert Path(key).name==key and digest(HERE/key)==h
        assert (other if actor=='derecha' else direct)['score']==inputs['score']
        np.testing.assert_allclose(score(a.nex,inputs['score']),[r['controls'] for r in rows],rtol=0,atol=1e-12)
        assert digest(root/'pose.json')==inputs['closed']
        assert manifest(root/'pose.json')['keys_sha256']==inputs['actor']
        if actor in ('iris','sienna','linux'):
            folder = HERE/'parallax-study'/('linux-dec' if actor=='linux' else actor)
            assert digest(folder/'keys.json')==inputs['actor']
        else:
            assert digest(root/'actor.json')==inputs['actor']
        metrics = manifest(root/'metrics.json')
        assert metrics['frames']==321 and not metrics['missing'] and metrics['endpoints']
        assert metrics['distinct']==len(set(r['sha256'] for r in rows))==320
        corr = [r[3] for r in metrics['samples']]
        assert len(corr)==81 and metrics['nose_median']==np.median(corr) and metrics['nose_min']==min(corr)
        for values in metrics['apertures'].values():
            assert [r[0] for r in values]==[0,49,141,211,299,320]
            assert values[0][1]==values[-1][1] and all(v[1]<values[0][1] for v in values[1:-1])
        if a.probe:
            probe(ROOT/(actor+'.mp4'),512,512,20,321)
        if actor in ('iris','sienna','cedar'):
            fixed(root)
            if a.probe:
                probe(ROOT/(actor+'-pair.mp4'),1024,512,16,49)
                probe(ROOT/(actor+'-detail.mp4'),1248,360,16,49)
    failed = manifest(ROOT/'sienna/first.json')
    assert not failed['achieved'] and failed['sides']['rightEye']['narrowing']<0
    paired = manifest(ROOT/'paired.json')
    for key,src,dst in [('cpu','iris','linux'),('mirror','sienna','derecha')]:
        entry=paired[key]
        assert len(entry['samples'])==321
        assert abs(np.mean([r[1] for r in entry['samples']])-entry['mae'])<1e-12
        for a,b,(k,err,peak,same) in zip(docs[src]['frames'],docs[dst]['frames'],entry['samples']):
            assert k==a['tick']==b['tick'] and same==(a['sha256']==b['sha256'])
            assert same==(err==peak==0)
            if key=='mirror':
                assert same==(a['controls']==b['controls'])
                assert b['controls']==[-v if i in [0,7] else v for i,v in enumerate(a['controls'])]
        assert sum(r[3] for r in entry['samples'])==entry['exact']
    assert paired['mirror']['exact']==190
    print('PASS 5 x 321 frames, same controls on 3 actors, CPU receipts, reversed direction and initial miss retained')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
