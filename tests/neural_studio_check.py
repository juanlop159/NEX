"""Recompute the controlled comparison from archived measurements and source frames."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import shutil
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'tools/neural'
sys.path[:0] = [str(ROOT/'tools'),str(HERE)]
from brief import expand
from motion_review import evaluate
from motion import encode_movie
from head_turn import project
from profile_review import measure
from render import digest


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    nex = Path(sys.argv[1]).resolve()
    entries = []
    for name,preset in (('left','left-turn'),('bounded','pivot')):
        folder = HERE/'profile-study'/name
        def data(file):
            return json.loads((folder/file).read_bytes())
        receipt = data('receipt.json')
        job = receipt['job']
        assert job==expand(json.loads((ROOT/f'examples/brief/{preset}.json').read_bytes()))
        for key,proof in receipt['source_sha256'].items():
            # Verify the exact archived runner as well as the still-shared kernels.
            source = folder.parent/'motion-177.py.txt' if key=='motion.py' else HERE/key
            if key=='articulation.py':
                source = HERE/'surface-study/articulation-178.py.txt'
            assert digest(source)==proof,key
        assert measure(folder,-1)==data('profile.json')
        observations = [json.loads(row) for row in (folder/'observations.jsonl').read_bytes().splitlines()]
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)
            for file in [folder/'receipt.json',*folder.glob('frame_*.png')]:
                shutil.copyfile(file,dst/file.name)
            encode_movie(nex,dst,job['fps'],job['frames'])
            assert evaluate(dst,'turn',lambda _:observations)==data('review.json')
            if 'head' in job:
                args = SimpleNamespace(nex=nex,width=job['width'],height=job['height'])
                for t,record in zip(receipt['track'],receipt['projection']):
                    _,proof = project(args,dst,job['head'],t)
                    assert record==proof
                reverse = deepcopy(observations)
                for frame in reverse:
                    frame['faces'][0]['yaw'][0][0] *= -1
                wrong = evaluate(dst,'turn',lambda _:reverse)
                assert {'missed-head-target','reversed-head'}<=set(wrong['flags'])
                missing = deepcopy(observations)
                missing[-1]['faces'] = []
                assert 'incomplete-head-track' in evaluate(dst,'turn',lambda _:missing)['flags']
            try:
                evaluate(dst,'turn',lambda _:observations[::-1])
            except ValueError:
                pass
            else:
                raise AssertionError('accepted reversed observations')
        entries.append(receipt)
        print('PASS',preset,'sources, brief, PNGs, observed patches')
    a,b = entries
    assert a['frames'][0]==b['frames'][0] and a['noise_sha256']==b['noise_sha256']
    assert a['job']=={k:v for k,v in b['job'].items() if k!='head'}
    assert a['track']==b['track'] and a['weights']==b['weights']
    assert len(b['projection'])==b['job']['frames']
    print('PASS matched control, first latent and first PNG')


if __name__=='__main__':
    main()
