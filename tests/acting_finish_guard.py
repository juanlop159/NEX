"""Verify compact preview, expanded replay, and isolation from earlier recipes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from acting_movie import ROOT,read,sha


def check(a):
    first=read(a.preview/'result.json')
    movie=read(a.movie/'result.json')
    request=movie['request']
    assert first['preview'] and not first['reused'] and not movie['preview']
    assert first['request']==request and request['finish']['version']=='nex-finish/1'
    assert request['fiber'] and request['cloth'] and request['ambient']
    ticks=[r['tick'] for r in first['frames']]
    assert len(ticks)>=6 and movie['reused']==ticks
    for item in first['frames']:
        k=item['tick']
        name=f'frame_{k:03d}.png'
        assert item==movie['frames'][k]
        assert sha(a.preview/name)==sha(a.movie/name)==item['sha256']
    cache=a.cache/'identity.json'
    assert read(cache)==request
    stamp=sha(cache)
    with tempfile.TemporaryDirectory() as work:
        target=Path(work)/'unexpected'
        cmd=[ROOT/'plano',a.night,a.take,'--foto','0','-c',a.cache,'-o',target]
        cases=[(['-q','--pelo'],'conflicts with --pelo'),
               (['-aft',*a.options],'different camera or source')]
        if 'bounce' in request:
            cases.append((['-q',*a.options],'different camera or source'))
        for args,error in cases:
            p=subprocess.run(cmd+args,capture_output=True,text=True,timeout=120)
            assert p.returncode==2 and error in p.stderr and 'Traceback' not in p.stderr,p.stderr
            assert not target.exists() and sha(cache)==stamp
    print(json.dumps(dict(reused=ticks,rejected=len(cases))))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('night','take','cache','preview','movie'):
        parser.add_argument(key,type=Path)
    parser.add_argument('options',nargs=argparse.REMAINDER)
    check(parser.parse_args())
