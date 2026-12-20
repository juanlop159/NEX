"""Compare raw RGB for matching NEX passes. Store lossless XOR against an eyes pass."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def read(path):
    with Image.open(path) as src:
        assert src.mode=='RGB' and src.size==(704,396)
        return np.asarray(src)


def receipt(root):
    doc=json.loads((root/'result.json').read_bytes())
    assert [r['tick'] for r in doc['frames']]==list(range(280))
    return doc


def source(doc):
    link=doc['identity']['continuity']
    return [link[k] for k in ('parent','control','frames','input','version')]


def raw(folder,doc,k):
    path=folder/f'frame_{k:03d}.png'
    assert sha256(path.read_bytes()).hexdigest()==doc['frames'][k]['sha256'],path.name
    return read(path)


def key(im):
    return sha256(im.tobytes()).hexdigest()


def table(root,file="rgb.sha256"):
    rows=[r.split() for r in (root/file).read_text().splitlines()]
    assert len(rows)==280
    for k,(sha,name) in enumerate(rows):
        assert re.fullmatch('[0-9a-f]{64}',sha) and name==f'frame_{k:03d}.png'
    return [row[0] for row in rows]


def write(folder,out,base):
    doc=receipt(folder)
    if base:
        before=receipt(base)
        assert source(doc)==source(before)
    out.mkdir()
    (out/'result.json').write_bytes((folder/'result.json').read_bytes())
    if base:
        (out/'xor').mkdir()
    keys=[]
    with (out/'rgb.sha256').open('x') as rows:
        for k in range(280):
            name=f'frame_{k:03d}.png'
            im=raw(folder,doc,k)
            print(key(im),name,file=rows)
            if base:
                original=raw(base,before,k)
                keys.append(key(original))
                delta=im^original
                if delta.any():
                    Image.fromarray(delta).save(out/'xor'/name)
    if base:
        # Tie reconstruction to decoded RGB, independent of PNG encoder.
        with (out/'base.sha256').open('x') as rows:
            for k,sha in enumerate(keys):
                print(sha,f'frame_{k:03d}.png',file=rows)


def compare(folder,out,base):
    doc=receipt(folder)
    remote=receipt(out)
    assert source(doc)==source(remote),'different source'
    a,b=(d['identity']['continuity'] for d in (doc,remote))
    assert a.get('fixation')==b.get('fixation'),'different direction or surface reflection'
    assert all(a.get(k,False)==b.get(k,False) for k in ('cornea','wet','skin','lids_only','pestanas'))
    if base:
        before=receipt(base)
        assert source(doc)==source(before)
        assert (out/'xor').is_dir()
        expected=table(out,'base.sha256')
    digests=table(out)
    differences={}
    for k,sha in enumerate(digests):
        name=f'frame_{k:03d}.png'
        local=raw(folder,doc,k)
        other=None
        if base:
            other=raw(base,before,k)
            assert key(other)==expected[k],f'base mismatch at {k}'
            delta=out/'xor'/name
            if delta.exists():
                other=other^read(delta)
        elif (out/name).is_file():
            other=raw(out,remote,k)
        if other is not None:
            assert key(other)==sha,f'invalid reconstruction at {k}'
        if key(local)==sha:
            continue
        differences[k]=None
        if other is not None:
            changes=np.abs(local.astype('i2')-other)
            y,x=np.nonzero(np.any(changes,axis=2))
            differences[k]=dict(pixels=len(x),max_delta=int(changes.max()),
                                bounds=list(map(int,[x.min(),y.min(),x.max(),y.max()])))
    return dict(equal=280-len(differences),different=differences,
                same_scripts=a['programs']==b['programs'],reconstructed=bool(base))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('turn',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    if a.write:
        write(a.turn,a.archive,a.base)
    result=compare(a.turn,a.archive,a.base)
    print(json.dumps(result,separators=(',',':')))
    if result['different']:
        raise SystemExit(3)
