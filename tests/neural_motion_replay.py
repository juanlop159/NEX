"""Linux/macOS stdlib test. Replay the NEX movie encoder from archived pixels."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    exe=args.nex.resolve()
    root=Path(__file__).resolve().parents[1]/'tools/neural'
    study=root/('profile-study' if args.profile else 'motion-study')
    names=('left','bounded') if args.profile else ('tilt','wrist','guided','palm')
    for name in names:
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
