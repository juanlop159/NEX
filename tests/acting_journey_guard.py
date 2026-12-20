"""A paused camera must not resume on a different order or a new source."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from acting_movie import ROOT,read,sha


def check(a):
    early,final=read(a.preview/'result.json'),read(a.film/'result.json')
    assert early['preview'] and not final['preview'] and not early['reused']
    assert early['request']==final['request']
    cuts=early['request']['journey']['cuts']
    ticks=sorted({0,279,*cuts,*(k-1 for k in cuts)})
    assert final['reused']==ticks==[r['tick'] for r in early['frames']]
    for row in early['frames']:
        k=row['tick']
        name=f'frame_{k:03d}.png'
        assert row==final['frames'][k]
        assert sha(a.preview/name)==sha(a.film/name)==row['sha256']
    cache=a.cache/'identity.json'
    stamp=sha(cache)
    failures=[]
    with tempfile.TemporaryDirectory() as td:
        output=Path(td)/'none'
        def reject(error,*args):
            proc=subprocess.run([*args,'-o',output],capture_output=True,timeout=120)
            assert proc.returncode==2 and error in proc.stderr.decode(),proc.stderr
            assert not output.exists() and sha(cache)==stamp
            failures.append(error)
        cmd=[ROOT/'plano',a.night,a.take,'-ftj','--foto','0','--cache',a.cache]
        reject('different camera or source',*cmd)
        reject('different camera or source',*cmd,'-d',a.sea,a.station)
        reject('different camera or source',*cmd,'-d',a.station)
        reject('overlapping paths',*cmd,'-d',a.station,a.station)
        redirect=Path(td)/'alias'
        redirect.symlink_to(a.station.resolve(),target_is_directory=True)
        assert redirect.is_dir() and redirect.samefile(a.station)
        reject('linked path',*cmd,'-d',redirect)
    print(json.dumps(dict(ticks=ticks,rejected=failures)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('night','take','station','sea','cache','preview','film'):
        p.add_argument(key,type=Path)
    check(p.parse_args())
