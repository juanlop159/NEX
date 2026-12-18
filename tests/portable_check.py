"""Compare offline Linux and WASI creator output in a newly built kit."""
import hashlib
import json
from pathlib import Path
import subprocess
import os
import sys
import wave

root = Path(sys.argv[1]).resolve(strict=True)


def run(engine, *args, reject=False):
    p = subprocess.run(['sh', *args], cwd=root, timeout=90, text=True,
                       stdout=subprocess.PIPE, env=dict(os.environ, NEX_ENGINE=engine))
    assert (p.returncode != 0) == reject, (args, p.returncode)
    return p.stdout


def render(engine):
    doctor = run(engine, 'nex', 'doctor')
    assert ('OS: linux' if engine == 'auto' else 'OS: wasip1') in doctor
    print(doctor)
    run(engine, 'nex', 'update', reject=True)
    run(engine, 'nex', 'rollback', reject=True)
    run(engine, 'nex', 'check', 'examples/creator/eclipse.nex')
    run(engine, 'demo.sh', 'still', '161', reject=True)
    def job(mode):
        result = json.loads(run(engine, 'demo.sh', mode, '320'))
        return root / result['job']
    still, clip = job('still'), job('clip')
    assert still != clip and not (still / 'resonance.wav').exists()
    frames = sorted(clip.glob('frame_*.png'))
    assert len(frames) == 48 and len(set(f.read_bytes() for f in frames)) == 48
    assert frames[0].read_bytes() == (still/'frame_000.png').read_bytes()
    audio = clip/'resonance.wav'
    with wave.open(str(audio)) as s:
        assert (s.getnchannels(), s.getframerate(), s.getnframes()) == (2,24000,48000)
        assert any(s.readframes(48000))
    movie = clip/'eclipse.avi'
    assert movie.read_bytes()[8:12] == b'AVI '
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in frames + [audio, movie]}
    print(engine, hashes[movie.name])
    return hashes


native = render('auto')
wasm = render('wasm')
assert native == wasm, [k for k in native if native[k] != wasm[k]]
print('PASS: 48 PNG, stereo PCM and AVI identical')
