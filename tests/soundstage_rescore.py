"""Rescore the published MP4 without private frames or model assets."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/soundstage'))
from rescore import STAGE, digest, inspect, manifest

STUDY = STAGE/'study'


def test(nex, render, tokens):
    script = STAGE/'rescore.py'
    base = STUDY/'film'
    receipt = manifest(STUDY/'packet/result.json')
    ref = manifest(STUDY/'remix/result.json')
    assert receipt['script'] == digest(script)
    assert receipt['source_result'] == digest(base/'result.json')
    assert receipt['source_mp4'] == digest(base/'film.mp4')
    assert receipt['job_sha256'] == ref['job_sha256']
    assert receipt['sound']['stems'] == ref['sound']['stems']
    if tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
        costs = {s:len(enc.encode_ordinary(s)) for s in (
            'pluck','cuerdas','{"voice":"pluck"}','Sol train pluck rain',
            'python3 tools/soundstage/rescore.py cuerdas --nex "$NEX" --render --out take')}
        assert costs['pluck'] < costs['cuerdas'] < costs['{"voice":"pluck"}']
        print(costs)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp)/'only'
        source.mkdir()
        output = Path(tmp)/'new'
        for name in ('film.mp4','job.json','result.json'):
            shutil.copyfile(base/name,source/name)
        cmd = [sys.executable,'-B',script,'--source',source,'--nex',nex,'--out',output]
        def refused(*args):
            proc = subprocess.run([*cmd,*args,'--render'],capture_output=True,timeout=30)
            assert proc.returncode and b'error:' in proc.stderr and not output.exists()
        for name in ('pluck','cuerdas'):
            plan = json.loads(subprocess.check_output([*cmd,name]))
            assert plan == dict(frames=280,seconds=14,voice=1,decode_frames=0,unet_steps=0,render=False)
            assert not output.exists()
        refused('piano')
        refused('invalid')
        for name in ('film.mp4','job.json'):
            with (source/name).open('ab') as stream:
                stream.write(b' ')
            refused('pad')
            shutil.copyfile(base/name,source/name)
        refused('pad','--out',source)
        print('PASS one-word edits, unchanged lead refusal, modified inputs and overwrite refusal')
        if render:
            subprocess.run([*cmd,'pluck','--render'],check=True,timeout=300)
            record = manifest(output/'result.json')
            assert record['job_sha256'] == ref['job_sha256'] == digest(output/'job.json')
            assert record['mp4'] == digest(output/'film.mp4')
            assert record['packets_and_clock'] == inspect(base/'film.mp4',280) == inspect(output/'film.mp4',280)
            assert not list(output.glob('*.png'))
            for stem,h in record['sound']['stems'].items():
                assert digest(output/(stem+'.wav')) == h
            if record['nex'] == ref['nex']:
                assert record['sound']['stems'] == ref['sound']['stems']
            assert record['sound']['stems']['music'] != manifest(base/'result.json')['sound']['stems']['music']
            print('PASS MP4-only rescore, identical compressed packets and timestamps')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--render',action='store_true')
    p.add_argument('--tokens',action='store_true')
    args = p.parse_args()
    test(args.nex.resolve(),args.render,args.tokens)
