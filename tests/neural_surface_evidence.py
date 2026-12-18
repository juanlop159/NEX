"""Audit the Linux stills and replay the two current movies without model files."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
STUDY = HERE/'surface-study'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]
from brief import expand
from head_turn import displacement, project
from motion import encode_movie, parse_motion
from motion_review import evaluate
from profile_review import measure
from render import WEIGHTS, digest
from review import read_image, review
from surface import rig


def read(path):
    return json.loads(path.read_bytes())


def current(folder):
    receipt = read(folder/'receipt.json')
    assert receipt['weights']==WEIGHTS
    for k,v in receipt['source_sha256'].items():
        source = STUDY/(k[:-3]+'-178.py.txt') if k in ('motion.py','articulation.py') else HERE/k
        assert Path(k).name==k and digest(source)==v,k
    return receipt


def stills():
    entries = []
    for name,preset in [('linux-full','cpu-detail'),('linux-lock','cpu-lock')]:
        folder = STUDY/name
        d = current(folder)
        assert (d['os'],d['arch'],d['backend'])==('Linux','aarch64','cpu')
        assert d['job']==expand({'image':preset})
        assert [r['steps'] for r in d['outputs']]==[16,9,10]
        assert (folder/'weights-mode.txt').read_text().strip()=='stream'
        probe = read(folder/'probe.json')
        assert probe['preflight_passed'] and len(probe['verified'])==5
        assert 0<int((folder/'peak.txt').read_text())<=int(probe['cgroup_memory_limit'])
        result = review(folder)
        original = read(folder/'review.json')
        for r,expected in zip(result,original):
            assert r['flags']==expected['flags']
            assert r['disposition']==expected['disposition']
            assert r['changed_pixels']==expected['changed_pixels']
            assert r['exterior_changes']==expected['exterior_changes']==0
        assert result[1]['disposition']=='reject' and 'structure-drift' in result[1]['flags']
        entries.append(d)
    a,b = entries
    assert a['latent_sha256']==b['latent_sha256']
    assert a['outputs'][0]['sha256']==b['outputs'][0]['sha256']
    assert a['job']=={k:v for k,v in b['job'].items() if k!='protect'}
    x,y,w,h = b['job']['protect'][0]
    for name,d in zip(('linux-full','linux-lock'),entries):
        root = STUDY/name
        base,candidate = (read_image(root,d['outputs'][j],file)[y:y+h,x:x+w]
                          for j,file in ((0,'image.png'),(2,'region-2.png')))
        count = int(np.any(base!=candidate,axis=2).sum())
        assert (count==0)==(name=='linux-lock')
        print(name,'changed pixels in measured face box',count)
    print('PASS Linux stills, 35 U-Net evaluations per job, same starting state, guarded face and rejections')


def movie(name,nex):
    folder = STUDY/name
    d = current(folder)
    job = d['job']
    brief = 'soft-turn' if name=='soft' else 'surface'
    assert job==expand(read(ROOT/f'examples/brief/{brief}.json'))
    assert len(d['frames'])==len(d['projection'])==len(d['track'])==job['frames']
    assert (d['os'],d['backend'])==(('Linux','cpu') if name=='linux-movie' else ('Darwin','metal'))
    obs = [json.loads(row) for row in (folder/'observations.jsonl').read_bytes().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for file in [folder/'receipt.json',*folder.glob('frame_*.png')]:
            shutil.copyfile(file,dst/file.name)
        encode_movie(nex,dst,job['fps'],job['frames'])
        assert digest(dst/'motion.avi')==d['movie_sha256']
        assert evaluate(dst,'turn',lambda _:obs)==read(folder/'review.json')
        assert measure(folder,-1)==read(folder/'profile.json')
        args = parse_motion(job)
        args.nex = nex
        for i,(t,reference) in enumerate(zip(d['track'],d['projection'])):
            grid,proof = project(args,dst,job['head'],t)
            if i==0:
                origin = grid
            delta = displacement(origin,grid,job['head'])
            if not i:
                delta[:,:,0] = 0
            _,proof['surface_sha256'] = rig(args,dst,job['head'],proof['yaw'],job['surface']['relief'],delta)
            assert proof==reference,(name,i)
    print('PASS',name,'exact AVI, frames, visibility, rig and observer replay')
    return d


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('nex',type=Path)
    parser.add_argument('--metal-only',action='store_true')
    args = parser.parse_args()
    stills()
    mac = movie('cubic',args.nex.resolve())
    soft = movie('soft',args.nex.resolve())
    disabled = current(STUDY/'staticprior')
    for other,amount in ((soft,.1),(disabled,0)):
        assert other['frames'][0]==mac['frames'][0]
        assert other['projection']==mac['projection']
        expected = dict(mac['job'],surface=dict(mac['job']['surface'],history=amount))
        assert other['job']==expected
    prior = read(HERE/'profile-study/bounded/receipt.json')
    assert mac['frames'][0]==prior['frames'][0]
    assert mac['noise_sha256']==prior['noise_sha256']
    assert {k:v for k,v in mac['job'].items() if k!='surface'}==prior['job']
    if not args.metal_only:
        linux = movie('linux-movie',args.nex.resolve())
        for key in ('job','noise_sha256','weights','track','projection'):
            assert mac[key]==linux[key],key
        assert linux['cpu_weights']=='stream'


if __name__=='__main__':
    main()
