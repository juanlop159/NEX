"""Offline regression for the portable Eclipse example using the stock CLI."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

root = Path(__file__).resolve().parents[1]
exe = Path(sys.argv[1]).resolve(strict=True)
scene = root/'examples/creator/eclipse.nex'
with tempfile.TemporaryDirectory() as name:
    job = Path(name)
    def run(*args, reject=False):
        p = subprocess.run([exe,*args], cwd=job, timeout=120,
                           env=dict(os.environ,NEX_NO_UPDATE='1'))
        assert (p.returncode != 0) == reject, args
    run('check',scene)
    run('run',scene,'161','1',reject=True)
    assert not list(job.iterdir())
    run('run',scene,'320','1')
    image = (job/'frame_000.png').read_bytes()
    assert not (job/'resonance.wav').exists()
    run('run',scene,'320','48')
    frames = sorted(job.glob('frame_*.png'))
    assert len(frames)==48 and frames[0].read_bytes()==image
    assert len(set(f.read_bytes() for f in frames))==48
    with wave.open(str(job/'resonance.wav')) as audio:
        assert (audio.getnchannels(), audio.getnframes(), audio.getframerate())==(2,48000,24000)
    run('movie','.','24','48','eclipse.avi')
    digest = hashlib.sha256((job/'eclipse.avi').read_bytes()).hexdigest()
    print('AVI',digest)
    # Reference from the independent Linux audit of #164, Go 1.23.x.
    assert digest=='51af10b43c4c70a9b3ec6d88b0b3bb8073c137bd6b4140e78dda8ea3718eb2d3'
