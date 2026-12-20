"""Independent RGB, edit and audio checks for the paired H.264 export."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from lumen_eyes import audio,digest,m
from lumen_relief_review import regressions
from ocular import packets
from shots import SCRIPT,plan


def fixture(nex):
    # Changes at the last and first ticks of adjacent shots.
    rows=[[0,0,0],[1,0,1],[2,1,1],[3,1,0],[4,0,0]]
    with tempfile.TemporaryDirectory() as td:
        for mode in ('interpret','run'):
            assert plan(nex,Path(td),rows,mode)==[[0,2,0,1],[2,4,1,1],[4,5,0,0]]
            for invalid in ([],[[0,0,2]],[[0,2,0]],[[1,0,0]]):
                try:
                    plan(nex,Path(td),invalid,mode)
                except subprocess.CalledProcessError:
                    continue
                raise AssertionError('bad schedule accepted')
    assert regressions(nex,[[.4,.4,1],[.5,.5000000001,-1],[2.,1.,1],[1.,2.,1]])==[1,2]
    assert regressions(nex,[[0,0,-1]])==[]
    print('PASS edit boundaries, rejected schedules, ties and small regressions')


def hashes(movie):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror',
        '-protocol_whitelist','file','-f','mov','-i',movie,'-map','0:v:0','-threads','1',
        '-pix_fmt','rgb24','-fps_mode','passthrough','-f','framemd5','pipe:1'],timeout=90)
    lines=[line.split(',') for line in raw.decode().splitlines() if not line.startswith('#')]
    assert len(lines)==280
    assert all(int(r[2])==i and int(r[4])==704*396*3 for i,r in enumerate(lines))
    return [r[-1].strip() for r in lines]


def audit(nex,before,after,folder):
    data=m.manifest(folder/'receipt.json')
    assert data['program']==digest(SCRIPT) and data['nex']==digest(nex)
    assert data['version']=='nex-shots/1'
    protected=[*range(82,146),*range(211,280)]
    assert data['reused']==len(protected)==133
    assert [c[:3] for c in data['cuts']]==[[0,82,0],[82,146,1],[146,211,0],[211,280,1]]
    normal,paired=[],[]
    for name,src in [('before',before),('after',after)]:
        proof=data['outputs'][name]
        movie=folder/(name+'.mp4')
        original=src/'film.mp4'
        assert proof['source']==digest(src/'result.json') and proof['sha256']==digest(movie)
        doc=m.manifest(src/'result.json')
        assert digest(original)==doc['exports']['film.mp4']
        for k in protected:
            assert doc['frames'][k]['role']==1
            f=f'frame_{k:03d}.png'
            assert digest(src/f)==doc['frames'][k]['sha256']==digest(before/f)
        assert audio(movie)==audio(original) and packets(movie)==packets(original)
        assert len(packets(movie)['packets'])==data['aac']
        normal.append(hashes(original))
        paired.append(hashes(movie))
    def changed(pair,indices):
        return [k for k in indices if pair[0][k]!=pair[1][k]]
    assert not changed(paired,protected)
    assert changed(paired,range(82)) and changed(paired,range(146,211))
    print(json.dumps(dict(protected=len(protected),normal=changed(normal,protected),
                          paired=changed(paired,protected),aac=data['aac']),separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',type=Path,nargs=3,metavar=('BEFORE','AFTER','PAIR'))
    args=p.parse_args()
    if args.job:
        audit(args.nex,*args.job)
    else:
        fixture(args.nex)
