"""Find sustained losses of cheek texture through turns, separately for PNG and MP4."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

from lumen_pupils import HERE,vector


def measure(nex,rows,mode='run'):
    with tempfile.TemporaryDirectory() as root:
        (Path(root)/'cheeks.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':')))
        reply=subprocess.check_output([nex.resolve(),mode,HERE/'cheeks.nex'],cwd=root,timeout=60,
                                      stderr=subprocess.PIPE,env=dict(os.environ,NEX_NO_UPDATE='1'))
    values=vector(reply.strip(),10).tolist()
    assert all(v==int(v) for v in values)
    return list(map(int,values))


def reference(rows):
    out=[]
    for i in (3,4):
        hits=[r for r in rows if r[i]>0]
        groups=itertools.groupby(enumerate(rows),key=lambda p:(p[1][1],p[1][0]-p[0],p[1][i]>0))
        missed=[[r[0] for _,r in g] for (_,_,hit),g in groups if not hit]
        longest=max(missed,key=len,default=[])
        out.extend([len(hits),sum(r[2] for r in hits),len(longest),
                    longest[0] if longest else 0,sum(r[i]==0 for r in rows)])
    return out


def margins(doc,medium):
    refs=doc['references']
    assert len(refs)==len(set(refs))==6
    target=refs.index(doc['actor'])
    def lead(record,tick):
        winner,*values=record['winners'][str(tick)]
        assert len(values)==len(refs)
        scores=[round(x*10**7) for x in values]
        assert refs[scores.index(max(scores))]==winner
        return scores.pop(target)-max(scores)
    assert len(doc[medium])==2
    return [[k,int(k in doc['shot']),int(k in doc['turn']),
             *[lead(record,k) for record in doc[medium]]] for k in doc['selected']]


def verify(nex,rows):
    expected=reference(rows)
    for mode in ('run','interpret'):
        assert measure(nex,rows,mode)==expected
    return expected


def challenge(nex):
    # Five non-positive margins split across two shots and a missing tick.
    rows=[[0,0,0,1,-1],[1,0,1,1,0],[2,1,1,1,-1],[3,1,1,1,-1],[5,1,0,1,0]]
    assert verify(nex,rows)==[5,3,0,0,0,0,0,2,0,2]
    for bad in ([5,1,0,0,0],[6,0,0,0,0],[6,1,2,0,0],[6,1,0,0,.1]):
        try:
            measure(nex,rows+[bad])
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('invalid texture history accepted')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--scores',type=Path,help='also compare the original measurements')
    args=parser.parse_args()
    challenge(args.nex)
    takes=json.loads((HERE/'measurements/cheeks.json').read_bytes())
    assert set(takes)=={'nai','ubuntu','vera','ciro','luz','ines'}
    for name,take in takes.items():
        for medium in ('png','mp4'):
            rows=take[medium]
            assert len(rows)==147 and sum(r[2] for r in rows)==74
            assert [r[0] for r in rows]==list(range(82))+list(range(146,211))
            assert [r[0] for r in rows if r[1]]==list(range(146,211))
            eyes=json.loads((HERE/'measurements/eyes'/(name+'-'+medium+'.json')).read_bytes())
            assert eyes['video']==take['video'] and eyes['actor']==take['actor']
            if args.scores:
                raw=json.loads((args.scores/('skin-'+name+'.json')).read_bytes())
                assert raw['take']==name and raw['actor']==take['actor']
                assert rows==margins(raw,medium)
            print(name,medium,verify(args.nex,rows))
