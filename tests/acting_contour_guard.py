"""Reject one corruption at a time on verified, prepared night copies. No rendering."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from acting_movie import ROOT,read,sha
from performance import identity


@contextmanager
def altered(path,raw):
    original=path.read_bytes()
    assert original!=raw
    try:
        path.write_bytes(raw)
        yield
    finally:
        path.write_bytes(original)


def check(exe,source,classic,tmp):
    def inspect(folder):
        return identity(SimpleNamespace(source=folder,nex=exe))[0]

    def copy(src,name):
        assert read(src/'result.json')['version']=='nex-night-assets/1'
        assert not any(p.is_symlink() for p in src.rglob('*'))
        return shutil.copytree(src,tmp/name)

    night=copy(source,'measured')
    valid=inspect(night)
    assert valid['contour']['applied']
    rejected=[]

    def refuse(message):
        try:
            inspect(night)
        except ValueError as exc:
            assert str(exc)==message,(message,str(exc))
            rejected.append(message)
        else:
            raise AssertionError('accepted invalid night: '+message)

    result=night/'result.json'
    data=read(result)
    data['contour']['pose_cells']+=1
    with altered(result,json.dumps(data).encode()):
        refuse('different contour measurement')
    scene=night/'assets/scene'
    record=scene/'scene.json'
    assert read(record)['free'] is True
    # Refresh the outer hash so the independent scene checks must run.
    for key,value,reason in [('free',False,'wrong background mode'),
                             ('locked',1,'independent scene lineage')]:
        doc=read(record)
        doc[key]=value
        with altered(record,json.dumps(doc).encode()):
            info=read(result)
            assert info['stages'][-1]['stage']=='scene'
            info['stages'][-1]['receipt']=sha(record)
            with altered(result,json.dumps(info).encode()):
                refuse(reason)
    for item,reason in [('scene.png','scene changed'),('scene.f32','invalid key checkpoint')]:
        path=scene/item
        raw=bytearray(path.read_bytes())
        raw[-1]^=1
        with altered(path,raw):
            refuse(reason)
    assert inspect(night)==valid

    if classic:
        base=copy(classic,'classic')
        assert not inspect(base).get('contour')
        backend=read(base/'assets/actor/actor.json')['backend']
        weights=tmp/'empty'
        weights.mkdir()
        out=tmp/'unauthorized'
        cmd=[sys.executable,ROOT/'nocturno',base,'--nex',exe,'--weights',weights,
             '--preparar','--contorno','--'+backend,'0','-o',out]
        proc=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
        reason='changing the contour needs a new location pass'
        assert proc.returncode==2 and not proc.stdout and proc.stderr.rstrip().endswith('error: '+reason),proc
        assert not out.exists() and not list(weights.iterdir())
        rejected.append(reason)
    return dict(refusals=len(rejected),reasons=rejected,restored=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--classic',type=Path)
    p.add_argument('--keep',type=Path,help='retain copies in a new directory')
    a=p.parse_args()
    if a.keep:
        tmp=a.keep.resolve()
        if any(tmp.is_relative_to(d.resolve()) for d in [a.source,a.classic] if d):
            p.error('use a separate output directory')
        tmp.mkdir()
        report=check(a.nex.resolve(),a.source,a.classic,tmp)
    else:
        with tempfile.TemporaryDirectory() as folder:
            report=check(a.nex.resolve(),a.source,a.classic,Path(folder).resolve())
    print(json.dumps(report,separators=(',',':')))
