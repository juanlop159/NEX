"""Verify a two-location batch and reject unapproved work without running models."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from acting_movie import ROOT,sha,read


def run(a):
    doc=read(a.folder/'locations.json')
    place=doc['places']
    mode='--'+doc['backend']
    assert len(place)==2 and doc['unet']==40
    def stamps():
        return {p.relative_to(a.folder):sha(p) for p in a.folder.rglob('*') if p.is_file()}
    original=stamps()
    rejected=[]
    def call(target,*args,error=None):
        proc=subprocess.run([ROOT/'viaje',a.source,target,*map(str,args)],capture_output=True,timeout=90)
        if error:
            assert proc.returncode==2 and error in proc.stderr.decode(),proc.stderr
            rejected.append(error)
            return
        assert proc.returncode==0 and not proc.stderr,proc.stderr
        return json.loads(proc.stdout)

    assert call(a.folder)==dict(backend=doc['backend'],locations=2,unet=0,remaining=0,reused=2)
    with tempfile.TemporaryDirectory() as td:
        # Budget errors must precede loading any model. CI stores the real
        # weights outside HOME. Never depend on them for negative tests.
        weights=Path(td)/'empty'
        weights.mkdir()
        call(a.folder,mode,20,'--weights',weights,error='budget exceeds remaining work')
        call(a.folder,*reversed(place),error='changed locations or source')
        folder=Path(td)/'batch'
        assert call(folder,*place)==dict(backend=doc['backend'],locations=2,unet=0,remaining=40)
        call(folder,place[0],place[0],error='repeated location')
        call(folder,'a'*65,error='brief English locations')
        call(folder,*place,mode,19,error='invalid choice')
        call(folder,*place,mode,60,'--weights',weights,error='budget exceeds requested work')
        call(folder,*place,'--metal' if mode!='--metal' else '--cpu',20,error='budget must match')
        assert not folder.exists()
        folder.symlink_to(a.folder.resolve(),target_is_directory=True)
        assert folder.is_dir() and folder.samefile(a.folder)
        call(folder,error='linked path')
    assert stamps()==original
    print(json.dumps(dict(files=len(original),rejected=rejected)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('folder',type=Path)
    run(parser.parse_args())
