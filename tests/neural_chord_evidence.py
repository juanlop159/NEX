"""Replay the measured hand and portrait experiments without neural weights."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
STUDY = HERE/'chord-study'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]

from brief import encode,series
from chord_review import review
from motion import encode_movie,parse_motion,validate_batch
from motion_review import evaluate
from profile_review import measure as profile
from render import digest,WEIGHTS
from turn_track import measure
from width_sensitivity import sensitivity,coverage


def read(path):
    return json.loads(path.read_bytes())


def replay(nex,name,preset,take=0):
    folder = STUDY/name
    d = read(folder/'receipt.json')
    job = d['job']
    parse_motion(job)
    expected = series(read(ROOT/f'examples/brief/{preset}.json'))
    assert encode(job)==encode(expected[take])
    assert d['weights']==WEIGHTS
    linux = name=='linux'
    assert (d['os'],d['arch'],d['backend'])==(
        ('Linux','aarch64','cpu') if linux else ('Darwin','arm64','metal'))
    keys = {'sample.nex','motion.py','temporal.nex','worker.py','render.py','articulation.py',
            'sd15_torch.py' if linux else 'sd15_mlx.py'}
    if 'joint' in job:
        keys.add('joint.nex')
        if 'hand' in job:
            keys.update(['digit.nex','digit.py','chord.py'])
    else:
        keys.update(['head.nex','head_turn.py','surface.nex','surface.py','acuity.py','pin.py'])
    archived = {'motion.py':STUDY/'motion-180.py.txt'}
    assert d['source_sha256']=={k:digest(archived.get(k,HERE/k)) for k in keys}
    if linux:
        assert d['cpu_weights']=='stream'
        assert 0<int((folder/'peak.txt').read_text())<=2600*1024**2
    observed = [json.loads(s) for s in (folder/'observations.jsonl').read_bytes().splitlines()]
    images = {'control':HERE/'rig-study/eyes','single':STUDY/'stud'}.get(name,folder)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for f in [folder/'receipt.json',folder/'observations.jsonl',*images.glob('frame_*.png')]:
            shutil.copyfile(f,dst/f.name)
        encode_movie(nex,dst,job['fps'],job['frames'])
        assert digest(dst/'motion.avi')==d['movie_sha256']
        result = evaluate(dst,'wave' if 'joint' in job else 'turn',lambda _:observed)
        assert result==read(folder/'review.json')
        if 'hand' in job:
            reference = STUDY/'wrist' if job['joint']['degrees']>0 else HERE/'motion-study/palm'
            check = review(dst,reference,nex)
            assert check==read(folder/'hand.json')
            if name=='fan':
                assert check['flags']==['P-width','T-width']
            if name=='edge':
                assert check['flags']==['T-width']
            print(name,check['decision'],check['flags'])
        elif 'head' in job:
            assert measure(dst)==read(folder/'track.json')
            assert profile(dst,-1)==read(folder/'profile.json')
            assert result['decision']=='reject' and 'yaw-jump' in result['flags']
            print(name,result['flags'])
    return d


def main(nex):
    for key,folder in [('left',HERE/'motion-study/palm'),('right',STUDY/'wrist')]:
        reference = read(STUDY/f'sensitivity-{key}.json')
        for method,fn in [('original',None),('continuous',coverage)]:
            result = sensitivity(folder,fn) if fn else sensitivity(folder)
            assert result==reference[method]
        assert max(r['delta_px'] for r in reference['continuous'].values())<2
    trials = [replay(nex,name,'stud-short',i)
              for i,name in enumerate(('control','ear','stud','mild'))]
    validate_batch([d['job'] for d in trials])
    for k,d in enumerate(trials,1):
        assert len(d['frame_seconds'])==(6 if k==1 else 0)
        assert d['batch']['take']==k and d['batch']['count']==4
        assert d['batch']['unet_calls']==(68 if k==1 else 0)
        assert d['projection']==trials[0]['projection']
        assert [f['latent'] for f in d['frames']]==[f['latent'] for f in trials[0]['frames']]
        assert d['frames'][0]==trials[0]['frames'][0]
    assert trials[0]['frames']==read(HERE/'rig-study/eyes/receipt.json')['frames']
    single = replay(nex,'single','stud')
    assert single['frames']==trials[2]['frames'] and 'batch' not in single
    longer = replay(nex,'twelve','turn12')
    assert longer['frames'][0]==single['frames'][0]
    assert longer['job']['frames']/longer['job']['fps']==1.5
    for name,preset in [('fan','fan'),('edge','fan-edge'),('wrist','wrist-right'),
                        ('right','fan-right'),('fit','fan-fit'),('linux','fan-right')]:
        replay(nex,name,preset)
    print('PASS five chains, preserved rejections, matched wrist, shared and standalone AVI and PNG digests')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]).resolve())
