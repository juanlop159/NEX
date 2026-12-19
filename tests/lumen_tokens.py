"""Compare two actual resume + photo sessions on the same frozen, local pause."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def compare(nex,scene,pause,cache):
    import tiktoken
    codec=tiktoken.get_encoding('o200k_base')
    def read(p):
        return json.loads(p.read_text())
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    checkpoint=read(pause)
    assert len(checkpoint['frames'])==43 and checkpoint['identity']['nex']==sha(nex)
    assert cache.is_dir() and not cache.is_symlink()
    expected=read(scene/'final/result.json')
    assert checkpoint['identity']==expected['identity'] and expected['frames'][:43]==checkpoint['frames']
    sessions={}
    for mode in ('explicit','short'):
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            cwd=Path(tmp)
            for name in ('retoma','lumen'):
                (cwd/name).symlink_to(ROOT/name)
            (cwd/'host').symlink_to(nex)
            movie=cwd/'film'
            output=movie/'final'
            output.mkdir(parents=True)
            shutil.copytree(scene/'control',movie/'control')
            shutil.copyfile(pause,output/'progress.json')
            for f in checkpoint['frames']:
                name='frame_%03d.png'%f['tick']
                shutil.copyfile(scene/'final'/name,output/name)
            opts=['--cache','../'+cache.name,'--nex','host']
            base=['./lumen','--from','film/control',*opts]
            commands=[base+['-o','film/final','--resume'],base+['-o','film/picks','--photos']]
            if mode=='short':
                commands=[['./retoma','film',*opts,'--photos']]
            messages=[]
            for cmd in commands:
                result=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,timeout=900)
                assert result.returncode==0 and not result.stderr,result.stderr
                text=shlex.join(cmd)
                reply=result.stdout.rstrip('\n')
                assert json.loads(reply)['unet']==0
                messages.append(dict(command=text,reply=reply,input=len(codec.encode(text)),output=len(codec.encode(reply))))
            doc=read(output/'result.json')
            assert all(doc[key]==expected[key] for key in ('identity','frames','audio','exports'))
            assert [(r['first'],r['count'],r['unet']) for r in doc['runs']]==[(0,43,0),(43,237,0)]
            photos=read(movie/'picks/result.json')
            assert len(photos['frames'])==4
            for folder,rows in ((output,doc['frames']),(movie/'picks',photos['frames'])):
                for f in rows:
                    assert f==expected['frames'][f['tick']]
                    assert sha(folder/('frame_%03d.png'%f['tick']))==f['sha256']
            for name,h in doc['exports'].items():
                assert sha(output/name)==h
            for name,h in doc['audio']['stems'].items():
                assert sha(output/(name+'.wav'))==h
            sessions[mode]=dict(messages=messages,photos=photos['identity']['ticks'],runs=doc['runs'])
    assert sessions['explicit']['photos']==sessions['short']['photos']
    return dict(encoding=codec.name,nex=sha(nex),paused=sha(pause),movie=expected['exports']['film.mp4'],
                stems=expected['audio']['stems'],sessions=sessions)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','scene','pause','cache'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.nex.resolve(),a.scene,a.pause,a.cache.resolve()),indent=2))
