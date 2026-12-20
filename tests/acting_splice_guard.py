"""Adverse cases for a portable two-take NEX delivery."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(tool,folder):
    receipt=folder/'result.json'
    sha=digest(receipt)
    def run(*args,fail=True):
        p=subprocess.run([tool,*args],capture_output=True,timeout=90)
        assert p.returncode==(2 if fail else 0) and b'Traceback' not in p.stderr,(args,p.stderr)
        if fail:
            assert not p.stdout
            return p.stderr.decode().strip().splitlines()[-1]
        return json.loads(p.stdout)
    answer=run('--check',folder,'--sha',sha,fail=False)
    errors={}
    with tempfile.TemporaryDirectory() as td:
        for change in ('time','motion','out','key','extra','packet','link','mix','image','program','sha'):
            target=Path(td)/change
            shutil.copytree(folder,target)
            doc=json.loads(receipt.read_bytes())
            still=str(doc['photos'][2])+'.png'
            if change=='time':
                doc['plan']['cut']+=1
            if change=='out':
                doc['sequence'][-1][2]-=1
            if change=='motion':
                doc['tracks'][0][doc['plan']['cut']-1][3]=1
            if change=='key':
                doc['sources'][1]['scene']=doc['sources'][0]['scene']
            if change=='extra':
                (target/'extra').touch()
            if change=='packet':
                doc['export']['packets']+=1
            if change=='link':
                (target/still).rename(Path(td)/'old.png')
                (target/still).symlink_to(folder/still)
            if change=='mix':
                mix=target/'mix.wav'
                data=mix.read_bytes()
                mix.write_bytes(data[:44]+data[44:][::-1])
                doc['files']['mix.wav']=digest(mix)
            if change=='image':
                Image.new('RGB',(896,504),(255,220,0)).save(target/still)
                doc['files'][still]=doc['sequence'][doc['photos'][2]][-1]=digest(target/still)
            if change=='program':
                doc['programs']['edit']['meter.nex']='0'*64
            if change=='sha':
                doc['actor']='0'*64
            (target/'result.json').write_text(json.dumps(doc))
            proof=['--sha',sha] if change=='sha' else []
            errors[change]=run('--check',target,*proof)
        errors['flags']=run('--check',folder,'-f')
        errors['missing']=run(folder,folder,folder)
    assert digest(receipt)==sha
    return dict(verified=answer,refused=len(errors),errors=errors,sha256=sha)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool',type=Path)
    parser.add_argument('delivery',type=Path)
    if not __debug__:
        parser.error('enable assertions')
    args=parser.parse_args()
    print(json.dumps(check(args.tool.resolve(),args.delivery.resolve())))
