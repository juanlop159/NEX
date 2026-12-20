"""Count the command and stdout for two executed deliveries of the same nine files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def trial(src):
    import tiktoken
    codec=tiktoken.get_encoding('o200k_base')
    # Bash already knows all four frame numbers. Charge neither discovery
    # nor the launch of the shell, and use brace expansion to keep it short.
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        shutil.copytree(src,d/'take',symlinks=True)
        (d/'entrega').symlink_to(ROOT/'entrega')
        result={}
        for key,line in [('nex','./entrega take -o kit'),('bash',None)]:
            if key=='bash':
                line='mkdir kit && cp take/{film.mp4,*.wav,frame_{'+indices+'}.png} kit'
            r=subprocess.run(['bash','--noprofile','--norc','-c',line],cwd=d,text=True,
                             capture_output=True,timeout=120)
            assert r.returncode==0 and not r.stderr,r.stderr
            reply=r.stdout.rstrip('\n')
            if key=='nex':
                assert json.loads(reply)==dict(files=9,unet=0)
                m=json.loads((d/'kit/manifest.json').read_text())
                indices=','.join('%03d'%x['tick'] for x in m['photos'])
                assert m['receipt']==sha(src/'result.json') and len(m['sha256'])==9
            files={p.name:sha(p) for p in (d/'kit').iterdir() if p.name!='manifest.json'}
            assert files==m['sha256']
            (d/'kit').rename(d/key)
            result[key]=dict(command=line,reply=reply,input=len(codec.encode(line)),output=len(codec.encode(reply)))
        return dict(encoding=codec.name,receipt=m['receipt'],movie=m['sha256']['film.mp4'],
                    media=m['sha256'],messages=result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('film',type=Path)
    a=p.parse_args()
    print(json.dumps(trial(a.film.resolve()),indent=2))
