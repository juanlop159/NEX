"""Verify a compact preview and explicit replay plus cache and batch isolation."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from acting_movie import ROOT,read,sha


def run(a):
    before=read(a.preview/'result.json')
    after=read(a.movie/'result.json')
    spec=before['request']
    assert before['preview'] and not before['reused'] and not after['preview']
    assert spec==after['request'] and spec['ambient']['version']=='nex-ambient/1'
    indices=[row['tick'] for row in before['frames']]
    assert indices==after['reused'] and len(indices)>=6
    for row in before['frames']:
        k=row['tick']
        name=f'frame_{k:03d}.png'
        assert row==after['frames'][k]
        assert sha(a.preview/name)==sha(a.movie/name)==row['sha256']
    cache=a.cache/'identity.json'
    stamp=sha(cache)
    batch=a.sets/'locations.json'
    receipt=sha(batch)
    plans=read(batch)
    assert len(plans['places'])==2
    fails=[]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        out=tmp/'unused'
        def reject(error,*args):
            cmd=[ROOT/'plano',a.night,a.take,*args,'--foto','0','-c',a.cache,'-o',out]
            result=subprocess.run(cmd,capture_output=True,timeout=120)
            assert result.returncode==2 and error in result.stderr.decode(),result.stderr
            assert not out.exists() and sha(cache)==stamp and sha(batch)==receipt
            fails.append(error)

        opts=['-ftj','--faro','2,365,64,160,204,345'] if spec.get('stage') else ['-fts']
        reject('different camera or source',*opts,'-v',a.sets)
        reject('not allowed with argument','-v',a.sets,'-d',a.sets/'1')
        link=tmp/'link'
        link.symlink_to(a.sets.resolve(),target_is_directory=True)
        assert link.samefile(a.sets)
        reject('linked path','-v',link)
        fake=tmp/'order'
        fake.mkdir()
        # Real slots, deliberately inconsistent batch metadata.
        for i in ('1','2'):
            shutil.copytree(a.sets/i,fake/i)
        for field,value,why in [('places',plans['places'][::-1],'different location batch'),
                                ('source','0'*64,'different location batch'),
                                ('program','1'*64,'different location program')]:
            (fake/'locations.json').write_text(json.dumps(dict(plans,**{field:value})))
            reject(why,'-av',fake)
    print(json.dumps(dict(reused=indices,rejected=fails)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('night','take','sets','cache','preview','movie'):
        p.add_argument(key,type=Path)
    run(p.parse_args())
