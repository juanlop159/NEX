"""Measure an actual pair of fresh CLI sessions with the same files and messages."""
import argparse
import json
from pathlib import Path
import platform
import shlex
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def compare(nex,run_audio):
    import tiktoken
    import hashlib
    import wave
    import os
    arch={'x86_64':'amd64','aarch64':'arm64'}.get(platform.machine(),platform.machine())
    default=ROOT/'bin'/('nex-'+platform.system().lower()+'-'+arch)
    assert default.resolve()==nex.resolve()
    text='Nai Eli tren+asiente+pulso/pad/sostiene'
    codec=tiktoken.get_encoding('o200k_base')
    sessions={}
    for compact in (False,True):
        samples=[]
        start=['./prism',text] if compact else ['python3','tools/beacon/take.py',text,'--nex',str(nex.relative_to(ROOT))]
        with tempfile.TemporaryDirectory() as folder:
            cwd=Path(folder)
            for name in ('prism','bin','tools'):
                (cwd/name).symlink_to(ROOT/name)
            for mode in ['plan','audio'] if run_audio else ['plan']:
                cmd=start.copy()
                if mode=='audio':
                    cmd+=['audio','score'] if compact else ['--audio','--out','score']
                line=shlex.join(cmd)
                proc=subprocess.run(cmd,cwd=cwd,env=dict(os.environ,NEX_NO_UPDATE='1'),
                                    capture_output=True,text=True,check=True,timeout=180)
                response=proc.stdout.rstrip('\n')
                assert not proc.stderr and len(response.splitlines())==1
                record=dict(command=line,reply=response,input=len(codec.encode(line)),output=len(codec.encode(response)))
                if mode=='audio':
                    assert json.loads(response)==dict(new=0,restored=0,takes=3,unet=0)
                    stems={}
                    for path in (cwd/'score').glob('*/*.wav'):
                        with wave.open(str(path)) as f:
                            assert (f.getnchannels(),f.getframerate(),f.getnframes())==(2,48000,672000)
                        stems[str(path.relative_to(cwd))]=hashlib.sha256(path.read_bytes()).hexdigest()
                    assert len(stems)==12
                    record['wav']=stems
                samples.append(record)
        sessions['prism' if compact else 'beacon']=samples
    for left,right in zip(sessions['beacon'],sessions['prism']):
        assert left['reply']==right['reply'] and left.get('wav')==right.get('wav')
    return dict(encoding=codec.name,platform=default.name,sessions=sessions)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('--audio',action='store_true')
    args=p.parse_args()
    print(json.dumps(compare(args.nex.resolve(),args.audio),indent=2))
