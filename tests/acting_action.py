"""Black-box checks on a real film, including internally rehashed corruptions."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cli,src,match=None,wide=None):
    def invoke(*args,fail=False):
        p=subprocess.run([cli,*args],capture_output=True,timeout=90)
        assert p.returncode==(2 if fail else 0) and b'Traceback' not in p.stderr,(p.stdout,p.stderr)
        if not fail:
            return json.loads(p.stdout)
        assert not p.stdout
        return p.stderr.decode().strip().splitlines()[-1]

    receipt=src/'result.json'
    doc=json.loads(receipt.read_bytes())
    proof=sha(receipt)
    clean=invoke('--check',src,'--sha',proof)
    assert clean['frames'] in (160,280) and len(clean['photos'])==len(doc['beats']) and clean['unet']==0
    if match:
        assert sha(src/'mix.wav')==sha(match/'resonance.wav')
        assert sha(src/'film.mp4')==sha(wide/'film.mp4')
        for k in clean['photos']:
            assert sha(src/f'{k}.png')==sha(wide/f'frame_{k:03d}.png')
    errors=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        if 'bounce' in doc:
            if wide:
                wide_doc=json.loads((wide/'result.json').read_bytes())['request']
                assert doc['bounce']==dict(wide_doc['bounce'],solver=wide_doc['programs']['tools']['bounce.nex'])
            altered=root/'renderer'
            shutil.copytree(src,altered)
            bad=json.loads(receipt.read_bytes())
            bad['bounce']['solver']='0'*64
            (altered/'result.json').write_text(json.dumps(bad))
            errors.append(invoke('--check',altered,fail=True))
            errors.append(invoke('--check',src,'-l',fail=True))
        elif wide:
            assert 'bounce' not in json.loads((wide/'result.json').read_bytes())['request']
        for i,change in enumerate(('still','mix','decision','clock','extra','link','cut','zero','export','packet','truncated','seal')):
            dst=root/str(i)
            shutil.copytree(src,dst)
            d=json.loads(receipt.read_bytes())
            name=str(clean['photos'][0])+'.png'
            pic=dst/name
            if change=='still':
                Image.new('RGB',(896,504),(255,255,255)).save(pic)
                d['files'][name]=sha(pic)
            elif change=='mix':
                mix=dst/'mix.wav'
                pcm=mix.read_bytes()
                mix.write_bytes(pcm[:44]+pcm[44:][::-1])
                d['files'][mix.name]=sha(mix)
            elif change=='decision':
                d['photos'][0]['review']=not d['photos'][0]['review']
            elif change=='clock':
                d['aac']='0'*64
            elif change=='extra':
                (dst/'extra').touch()
            elif change=='link':
                pic.rename(root/'outside.png')
                pic.symlink_to(root/'outside.png')
            elif change=='cut':
                d['cuts']=[d['beats'][0]]
            elif change=='zero':
                d['cuts']=[0]
            elif change=='export':
                d.pop('export')
            elif change=='packet':
                d['export']['packets']+=1
            elif change=='truncated':
                (dst/'film.mp4').write_bytes(b'?')
            elif change=='seal':
                d['origin']='0'*64
            (dst/'result.json').write_text(json.dumps(d))
            args=['--sha',proof] if change=='seal' else []
            errors.append(invoke('--check',dst,*args,fail=True))
        for args in ((src,src),(src,src/'nested'),('--check',src,'-j'),(src,root/'out','--sha',proof)):
            errors.append(invoke(*args,fail=True))
        assert not (root/'out').exists() and not (src/'nested').exists()
    assert sha(receipt)==proof
    print(json.dumps(dict(refusals=len(errors),errors=errors,verified=clean,
                          matched=bool(match),sha256=proof),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cli',type=Path)
    p.add_argument('delivery',type=Path)
    p.add_argument('--match',nargs=2,type=Path,metavar=('TAKE','WIDE'))
    a=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    run(a.cli.resolve(),a.delivery.resolve(),*(a.match or []))
