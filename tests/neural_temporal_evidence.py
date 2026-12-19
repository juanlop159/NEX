"""Replay spatial maps, movie encoding, midpoint study and still receipts offline."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
STUDY = HERE/'temporal-study'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]

from brief import encode,expand
from camera_review import camera,still as face_centers
from inbetween import read
from layers import Layers
from midpoint_review import evaluate,summarize
from mosaic import validate
from motion import encode_movie,parse_motion,plan
from render import digest,WEIGHTS


def load(p):
    return json.loads(p.read_bytes())


def request(name):
    return load(ROOT/f'examples/brief/{name}.json')


def check_sources(r,keys):
    assert r['source_sha256']=={k:digest(HERE/k) for k in keys}
    if 'job' in r:
        assert r['weights']==WEIGHTS and r['elapsed_s']>0 and r['process_rss_bytes']>0


def clip(nex,folder):
    name = folder.name
    r,rgb = read(folder)
    job = r['job']
    spec = 'harbour-cpu' if name=='linux' else name
    assert encode(job)==encode(expand(request(spec)))
    backend = 'sd15_torch.py' if name=='linux' else 'sd15_mlx.py'
    check_sources(r,['temporal.nex','motion.py','sample.nex','render.py','worker.py',backend,
                     'layers.nex','layers.py','articulation.py'])
    assert len({item['sha256'] for item in r['frames']})==len(rgb)==len(r['frame_seconds'])
    assert len({item['latent'] for item in r['frames']})==len(rgb)
    if name=='linux':
        assert (r['os'],r['arch'],r['backend'],r['cpu_weights'])==('Linux','aarch64','cpu','stream')
        assert 0<int((folder/'peak.txt').read_text())<=2600*1024**2
    else:
        assert r['os']=='Darwin' and r['backend']=='metal' and r['mlx_peak_bytes']>0
    a = parse_motion(job)
    a.nex = nex
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        track,schedule = plan(nex,job,d)
        assert track==r['track'] and schedule==r['sharing']
        motion = Layers(a,d,job,track)
        assert r['layer_track']==motion.proofs
        outside = max(m['outside'] for m in motion.proofs)
        assert (outside>0)==(name in ('tideline','flight'))
        for item in r['frames']:
            shutil.copyfile(folder/item['file'],d/item['file'])
        encode_movie(nex,d,job['fps'],len(rgb))
        assert digest(d/'motion.avi')==r['movie_sha256']
    if name=='tideline':
        return
    double = load(folder/'double.json')
    assert double['original_receipt_sha256']==digest(folder/'receipt.json')
    assert double['unet_calls']==0 and double['fps']==2*job['fps']
    assert len(double['frames'])==2*len(rgb)-1
    check_sources(double,['inbetween.py','flow.py','fusion.json','fusion.nex','motion.py',
                          'render.py','review.py','worker.py'])
    for i,f in enumerate(double['frames']):
        if i%2:
            assert f['pair']==[i//2,i//2+1]
            assert abs(sum(f['mean_weights'])-1)<1e-6
        else:
            assert f['original']==i//2 and f['sha256']==r['frames'][i//2]['sha256']


def still(name):
    d = STUDY/name
    r = load(d/'receipt.json')
    job = r['job']
    preset = 'helmet' if name=='helmet-linux' else name
    assert r['version']=='nex-mosaic/1' and encode(job)==encode(expand(request(preset)))
    a = validate(job,r['restart'])
    backend = 'sd15_torch.py' if name in ('helmet-cpu','helmet-linux') else 'sd15_mlx.py'
    check_sources(r,['mosaic.nex','mosaic.py','sample.nex','render.py','worker.py',backend])
    assert r['unet_calls']==a.steps+4*(a.steps-r['restart'])
    for file,k in [('base.png',1),('image.png',2)]:
        assert digest(d/file)==r['outputs'][file]
        with Image.open(d/file) as image:
            assert image.mode=='RGB' and image.size==(k*a.width,k*a.height)
            image.verify()
    quality = load(d/'quality.json')
    assert quality['receipt_sha256']==digest(d/'receipt.json')
    assert quality['source_sha256']=={f:digest(HERE/f) for f in ('consistency.py','flow.py')}
    assert quality['png_sha256']==digest(d/'consistent.png')
    assert quality['area_mae']==0 and 0<quality['maximum_luma_transfer']<=10
    rgb = np.asarray(Image.open(d/'consistent.png'))
    base = np.asarray(Image.open(d/'base.png')).astype('i')
    assert np.array_equal(rgb.reshape(a.height,2,a.width,2,3).sum(axis=(1,3)),4*base)
    partner = {'lighthouse':'harbour','hummingbird':'nectar','helmet':'approach'}.get(name)
    if partner:
        assert r['outputs']['base.png']==digest(STUDY/partner/'frame_000.png')


def benchmark(nex):
    selected = [HERE/name for name in ('rig-study/strong','chord-study/edge','motion-study/tilt',
                'profile-study/bounded','rig-study/linux-narrow')]
    selected += [STUDY/name for name in ('flight','harbour','nectar','linux')]
    expected = load(STUDY/'held-out.json')
    assert len(selected)==len(expected['studies'])==9
    values = []
    for folder,trial in zip(selected,expected['studies']):
        result = evaluate(nex,folder)
        assert trial['source']==result['source']
        assert len(trial['held_out'])==len(result['held_out'])
        for a,b in zip(trial['held_out'],result['held_out']):
            assert (a['sha256'],a['target'],a['active'])==(b['sha256'],b['target'],b['active'])
            for method in ('average','copy','fine','coarse','learned'):
                for key in ('mae','moving_mae','mse'):
                    assert a['metrics'][method][key]==b['metrics'][method][key],(folder,a['target'],method,key)
        values.extend(result['held_out'])
    assert len(values)==29
    metrics = summarize(values)
    for key in ('mae','moving_mae','mse'):
        assert metrics['learned'][key]==expected['summary']['learned'][key]
        assert metrics['learned'][key]<min(v[key] for k,v in metrics.items() if k!='learned')
    print('PASS exact reconstruction metrics for 29 frames in 9 clips')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',action='store_true')
    a = p.parse_args()
    for name in ('flight','tideline','harbour','nectar','linux','approach'):
        clip(a.nex.resolve(),STUDY/name)
        print('PASS',name)
    for name in ('helmet','hummingbird','lighthouse','helmet-cpu','helmet-linux'):
        still(name)
        print('PASS',name)
    cpu,metal = (load(STUDY/k/'receipt.json') for k in ('helmet-linux','helmet'))
    for k in ('job','weights','sigma','restart','restart_seed','unet_calls'):
        assert cpu[k]==metal[k]
    assert (cpu['backend'],cpu['os'],metal['backend'])==('cpu','Linux','metal')
    for name,metrics in load(STUDY/'platforms.json').items():
        a0,b0 = [np.asarray(Image.open(STUDY/k/name),dtype=int) for k in ('helmet-linux','helmet')]
        assert float(np.abs(a0-b0).mean())==metrics['mae']
    assert camera(STUDY/'approach')==load(STUDY/'approach/camera.json')
    assert face_centers(STUDY/'helmet')==load(STUDY/'helmet/centers.json')
    linux = load(STUDY/'linux/double-linux.json')
    mac = load(STUDY/'linux/double.json')
    assert linux['os']=='Linux' and mac['os']=='Darwin'
    for k in ('source_sha256','original_receipt_sha256','movie_sha256'):
        assert linux[k]==mac[k]
    assert [f['sha256'] for f in linux['frames']]==[f['sha256'] for f in mac['frames']]
    print('PASS camera trajectory, facial observations and cross-platform interpolation')
    if a.tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        for key in ('harbour','nectar','approach','helmet','hummingbird','lighthouse'):
            q = request(key)
            full = len(enc.encode_ordinary(encode(expand(q))))
            small = len(enc.encode_ordinary(encode(q)))
            assert small<full
            print(encode(dict(name=key,encoding=enc.name,full=full,brief=small)))
    benchmark(a.nex.resolve())
