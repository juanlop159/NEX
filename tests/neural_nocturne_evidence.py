"""Recompute the published night study on a clean, weight-free host."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from attention import score
from nocturne import lighting
from nocturne_review import compare, frame
from portrait_review import observations
from render import WEIGHTS, digest

ROOT = HERE/'nocturne-study'


def read(name):
    return json.loads((ROOT/name).read_text())


def check(nex,probe):
    files = set()
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        sha,name = line.split('  ')
        path = ROOT/name
        assert path.resolve().is_relative_to(ROOT.resolve()) and not path.is_symlink()
        assert name not in files and digest(path)==sha,name
        files.add(name)
    assert files=={str(f.relative_to(ROOT)) for f in ROOT.rglob('*') if f.is_file()
                   and f.name!='SHA256SUMS'}
    new,free = (read(name+'/scene.json') for name in ('midnight','midnight-free'))
    assert not new['free'] and free['free']
    assert new['spec']==json.loads((HERE/'scenes/sol-midnight.json').read_text())
    for key in ('actor','spec','noise','nex','weights','unet','backend','source'):
        assert new[key]==free[key],key
    assert new['actor']==digest(ROOT/'actor.json') and new['weights']==WEIGHTS
    for folder,doc in [('midnight',new),('midnight-free',free)]:
        assert digest(ROOT/folder/'scene.png')==doc['png']
    count = 0
    takes = {}
    for name in ('passage','macro','matched','day','stay','cedar','flip','before','dry',
                 'sparse','seek','studio/take','port','linux/take','cpucheck','linux-film'):
        path = ROOT/name
        d = read(name+'/take.json')
        assert d['version']=='nex-nocturne/1'
        settings = d['inputs']
        assert settings['decoder']==WEIGHTS['taesd_decoder']
        for file,sha in settings['source'].items():
            assert digest(HERE/file)==sha,file
        if name not in ('cedar','macro','sparse'):
            assert settings['actor']==digest(ROOT/'actor.json')
            assert settings['pose']==digest(ROOT/'pose.json')
            scene = ('night' if name in ('matched','before') else 'linux' if name.startswith('linux')
                     else 'port' if name in ('port','cpucheck') else 'midnight')
            assert settings['scene']==digest(ROOT/scene/'scene.json')
        rows = score(nex,settings['score'])
        signals = lighting(nex,rows,settings['score']['fps'],settings['side'],settings['turn'])
        records = d['frames']
        frames = {r['tick']:r['sha256'] for r in records}
        assert len(frames)==len(records)>0
        if not d['preview']:
            assert list(frames)==list(range(len(rows)))
            assert frames[0]==frames[len(rows)-1] and d['movie_sha256']
        for r in records:
            i = r['tick']
            assert 0<=i<len(rows) and r['min_step']>.12
            assert np.allclose(r['signal'],signals[i],rtol=0,atol=1e-5)
            assert np.allclose(r['controls'],rows[i],rtol=0,atol=1e-5)
        for f in path.glob('frame_*.png'):
            assert digest(f)==frames[int(f.stem[6:])]
            count += 1
        if (path/'obs.jsonl').exists():
            obs = observations(path)
            assert set(obs)==set(frames) and all(obs.values())
        takes[name] = frames
    for name in ('seek','studio/take'):
        assert all(takes['passage'][k]==v for k,v in takes[name].items())
    for name,control in [('passage','dry'),('macro','sparse')]:
        for k in (18,77,161,225,260):
            assert takes[name][k]==takes[control][k]
    for k in (0,120):
        assert abs(frame(ROOT/'port',k)-frame(ROOT/'linux/take',k)).mean()<.2
    for name,other,chosen in [('port','linux/take',(0,120)),('cpucheck','linux-film',(0,54,132))]:
        a,b = [read(k+'/take.json')['inputs'] for k in (name,other)]
        assert a['backend']=='metal' and b['backend']=='cpu'
        assert all(a[k]==b[k] for k in ('actor','pose','wind','score','turn','side','mode'))
        ref = read('cpu.json')[name]
        assert len(ref)==9
        for k in chosen:
            diff = abs(frame(ROOT/name,k)-frame(ROOT/other,k))
            assert abs(float(diff.mean())-ref[str(k)]['mean'])<1e-5
            assert diff.max()==ref[str(k)]['maximum']
    baseline = read('legacy/take.json')
    candidate = read('matched/take.json')
    assert digest(ROOT/'legacy/frame_000.png')==baseline['frames'][0]['sha256']
    for key in ('actor','scene','pose','wind','score','style','rig','decoder','nex'):
        assert baseline['inputs'][key]==candidate['inputs'][key]
    assert [r['controls'] for r in baseline['frames']]==[r['controls'] for r in candidate['frames']]
    data = compare(ROOT)
    def verify(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for k in a:
                verify(a[k],b[k])
        else:
            assert np.allclose(a,b,rtol=0,atol=1e-5),(a,b)
    verify(data,read('measurements.json'))
    light = data['light']
    for key,prior in [('matched','before'),('passage','day')]:
        s = light[key]
        assert s['background']<light[prior]['background']*.5
        assert s['lamp']>max(s['left'],s['right'])
    assert light['matched']['lamp']>light['uniform']['lamp']
    assert light['passage']['left']<light['passage']['right']
    assert light['flip']['left']>light['flip']['right']
    poses = data['poses']
    def travel(name,metric):
        return abs(poses[name]['40'][metric]-poses[name]['120'][metric])
    for key in ('offset_px','width_ratio'):
        assert travel('passage',key)>travel('stay',key)
    assert min(p['cheek_r'] for p in poses['passage'].values())>max(
        p['cheek_r'] for p in poses['cedar'].values())
    for obs in data['glints'].values():
        assert all(a>b for a,b in zip(obs['0'],obs['179']))
    clips = [('Nocturno',280,512),('Misma-calle',160,1024),('Iris',280,512),('Puerto-Linux',160,512)]
    for movie,n,w in clips:
        if probe:
            raw = subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
                                           '-of','json',str(ROOT/(movie+'.mp4'))],timeout=90)
            streams = json.loads(raw)['streams']
        else:
            streams = read(movie+'.json')['streams']
        v, = streams
        assert int(v['nb_read_frames'])==n and v['r_frame_rate']=='20/1'
        assert (v['width'],v['height'],v['codec_name'])==(w,512,'h264')
    print('PASS',count,'PNGs, 14 seek samples, 10 closed lids, four clips, controls and measurements',
          '(decoded)' if probe else '(metadata)')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--probe',action='store_true')
    args = p.parse_args()
    check(args.nex.resolve(),args.probe)
