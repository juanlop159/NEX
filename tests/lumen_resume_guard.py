"""Replay a copied 43-frame Giro checkpoint and reject three damaged variants."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def exercise(a,folder):
    pause=json.loads(a.pause.read_bytes())
    assert len(pause['frames'])==43
    destination=folder/'next'
    destination.mkdir()
    state=destination/'progress.json'
    for k in range(43):
        name=f'frame_{k:03d}.png'
        shutil.copyfile(a.full/name,destination/name)
    state.write_bytes(a.pause.read_bytes())
    def attempt(accept=False):
        args=[ROOT/'giro',a.source,'--control',a.control,'-o',destination,
              '--cache',a.cache,'--nex',a.nex,'--resume','--pause','1']
        if a.portrait:
            args.extend(['--portrait',a.portrait])
        original=state.read_bytes()
        result=subprocess.run(args,capture_output=True,timeout=90)
        assert b'Traceback' not in result.stderr
        if accept:
            assert result.returncode==0 and json.loads(result.stdout)==dict(paused=44,unet=0),result
            assert (destination/'frame_043.png').read_bytes()==(a.full/'frame_043.png').read_bytes()
        else:
            assert result.returncode!=0 and state.read_bytes()==original,result
            assert not (destination/'frame_043.png').exists()
    image=destination/'frame_014.png'
    old=image.read_bytes()
    image.write_bytes(b'damaged')
    attempt()
    image.write_bytes(old)
    pause['identity']['continuity']['source']='0'*64
    state.write_text(json.dumps(pause))
    attempt()
    state.write_bytes(a.pause.read_bytes())
    image.unlink()
    image.symlink_to(a.full/image.name)
    attempt()
    image.unlink()
    image.write_bytes(old)
    attempt(True)
    print('PASS changed frame, wrong source, symlink, exact frame 43 on resume')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','control','source','cache','full','pause'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--portrait',type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exercise(a,Path(tmp))
