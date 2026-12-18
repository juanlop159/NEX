"""Linux/macOS stdlib test. Replay the NEX movie encoder from archived pixels."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    exe=Path(sys.argv[1]).resolve()
    study=Path(__file__).resolve().parents[1]/'tools/neural/motion-study'
    for name in ('tilt','wrist','guided','palm'):
        original=study/name
        d=json.loads((original/'receipt.json').read_bytes())
        fps,count=d['job']['fps'],d['job']['frames']
        assert len(d['frames'])==count
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)
            for i,record in enumerate(d['frames']):
                file=original/f'frame_{i:03d}.png'
                assert record['file']==file.name and sha256(file.read_bytes()).hexdigest()==record['sha256']
                shutil.copyfile(file,destination/file.name)
            with wave.open(str(destination/'resonance.wav'),'wb') as f:
                f.setnchannels(2)
                f.setsampwidth(2)
                f.setframerate(48000)
                f.writeframes(bytes(4*count*48000//fps))
            subprocess.run([str(exe),'movie','.',str(fps),str(count),'out.avi'],cwd=destination,
                           timeout=60,env=dict(os.environ,NEX_NO_UPDATE='1'),check=True)
            key=sha256((destination/'out.avi').read_bytes()).hexdigest()
            assert key==d['movie_sha256']
            print('PASS',name,count,'frames, exact AVI',key)


if __name__=='__main__':
    main()
