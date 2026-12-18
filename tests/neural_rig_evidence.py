"""Verify projected finger tracks and visibility-weighted face evidence without weights."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
STUDY = HERE/'rig-study'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]
from brief import encode, series
from digit import skeleton
from digit_review import measure as finger
from motion import encode_movie
from motion_review import evaluate
from profile_review import measure as face
from render import digest, WEIGHTS
from select_digit import select


def read(path):
    return json.loads(path.read_bytes())


def replay(nex,name,request,take):
    folder = STUDY/name
    d = read(folder/'receipt.json')
    job = d['job']
    assert encode(job)==encode(series(read(ROOT/f'examples/brief/{request}.json'))[take])
    assert d['weights']==WEIGHTS and len(d['frames'])==job['frames']==6
    hand = 'digit' in job
    linux = name in ('linux','linux-narrow')
    assert (d['os'],d['arch'],d['backend'])==(
        ('Linux','aarch64','cpu') if linux else ('Darwin','arm64','metal'))
    if linux:
        assert d['cpu_weights']=='stream' and 0<int((folder/'peak.txt').read_text())<=2600*1024**2
    sources = {'temporal.nex','motion.py','sample.nex','render.py','worker.py','articulation.py',
               'sd15_torch.py' if linux else 'sd15_mlx.py'}
    sources.update({'joint.nex','digit.nex','digit.py'} if hand else
                   {'head.nex','head_turn.py','surface.py','surface.nex','acuity.py'})
    archived = {'motion.py':STUDY/'motion-179.py.txt','digit.py':STUDY/'digit-179.py.txt'}
    assert {k:digest(archived.get(k,HERE/k)) for k in sources}==d['source_sha256']
    obs = [json.loads(s) for s in (folder/'observations.jsonl').read_bytes().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for f in [folder/'receipt.json',*folder.glob('frame_*.png')]:
            shutil.copyfile(f,dst/f.name)
        encode_movie(nex,dst,job['fps'],job['frames'])
        assert digest(dst/'motion.avi')==d['movie_sha256']
        result = evaluate(dst,'wave' if hand else 'turn',lambda _:obs)
        assert result==read(folder/'review.json')
        if hand:
            assert [skeleton(nex,dst,job['digit'],t)[1] for t in d['track']]==d['digit_track']
            measured = finger(folder,HERE/'motion-study/palm')
            assert measured==read(folder/'digit.json')
            if name in ('wide','linux'):
                assert 'adjacent_width_delta_px' in measured['flags']
            if name in ('narrow','linux-narrow'):
                assert not (result['flags'] or measured['flags'])
                assert job==series(read(ROOT/'examples/brief/bend.json'))[0]
            print(name,result['flags'],measured['flags'])
        else:
            control = read(HERE/'surface-study/soft/receipt.json')
            assert d['projection']==control['projection']
            assert [r['latent'] for r in d['frames']]==[r['latent'] for r in control['frames']]
            assert d['frames'][0]==control['frames'][0] and d['frames'][-1]!=control['frames'][-1]
            assert face(folder,-1)==read(folder/'profile.json')
            assert result['decision']=='reject' and 'yaw-jump' in result['flags']
            print(name,result['flags'])


def selection(nex,names,expected):
    with tempfile.TemporaryDirectory() as tmp:
        folders = []
        for name in names:
            folder = Path(tmp)/name
            shutil.copytree(STUDY/name,folder)
            encode_movie(nex,folder,4,6)
            folders.append(folder)
        def run():
            return select(nex,HERE/'motion-study/palm',folders)
        assert run()==read(STUDY/expected)
        # A falsified target or mixed intent must never become the winner.
        receipt = folders[1]/'receipt.json'
        data = read(receipt)
        for key in ('xyz','spread'):
            changed = read(receipt)
            if key=='xyz':
                changed['digit_track'][2]['xyz'][3][0] += 2
            else:
                changed['job']['digit']['spread'] += 1
            receipt.write_text(json.dumps(changed))
            try:
                run()
            except ValueError:
                pass
            else:
                raise AssertionError('changed finger goal accepted')
            receipt.write_text(json.dumps(data))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    nex = Path(sys.argv[1]).resolve()
    for item in [('eyes','eyes',0),('mild','eye-takes',0),('strong','eye-takes',1),
                 ('wide','index',0),('narrow','finger-takes',0),('middle','finger-takes',1),
                 ('linux','index',0),('linux-narrow','bend',0)]:
        replay(nex,*item)
    selection(nex,['wide','narrow'],'metal-selection.json')
    selection(nex,['linux','linux-narrow'],'cpu-selection.json')
    print('PASS shared face latents, articulated trajectories, source hashes, movies and review decisions')
