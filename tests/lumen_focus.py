"""Locate short review clips for the frozen wet-eye and face-shape failures."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from lumen_eyes_review import HERE,baseline,review
from lumen_shape import CAST,brief,report
from continuity import ENV,vector


def plan(exe,marks,n):
    names=list(marks)
    masks=[[int(t in marks[name]) for t in range(280)] for name in names]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'focus.json').write_text(json.dumps([n,masks]))
        results=[]
        for mode in ('run','interpret'):
            data=subprocess.check_output([exe,mode,HERE/'focus.nex'],cwd=tmp,env=ENV,timeout=30)
            result={name:[] for name in names}
            for line in data.splitlines():
                i,k=vector(line,2)
                assert 0<=i<len(names) and 0<=k<280 and int(i)==i and int(k)==k
                result[names[int(i)]].append(int(k))
            results.append(result)
    assert results[0]==results[1]
    for name,ticks in marks.items():
        # Independent dynamic program over every permissible start.
        # dp[t] is the minimum count to cover remaining marks from t.
        dp=[0]*281
        for t in reversed(range(280)):
            dp[t]=dp[t+1] if t not in ticks else 1+min(
                dp[s+n] for s in range(max(0,t-n+1),min(t,280-n)+1))
        covered=set()
        for center in result[name]:
            start=max(0,min(280-n,center-n//2))
            covered.update(range(start,start+n))
        assert ticks<=covered and dp[0]==len(result[name])
    return {k:v for k,v in result.items() if v}


def fixture(exe):
    marks=dict(empty=set(),ends={0,279},dense=set(range(280)),
               uneven={0,1,19,20,23,38,39,59,60,61,83,261,279})
    for n in [1,2,19,20,59,60]:
        result=plan(exe,marks,n)
        assert 'empty' not in result and len(result['ends'])==2
    for bad in [0,61,2.5]:
        try:
            plan(exe,marks,bad)
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('accepted invalid length')


def inspect(exe,n,sight=False):
    folder=HERE/'measurements'/('sight' if sight else 'wet')
    docs=[json.loads(p.read_bytes()) for p in sorted(folder.glob('*.json'))]
    for d in docs:
        baseline(d)
    gaze=review(exe,docs)
    assert set(gaze)==set(CAST)
    losses=brief({m:report(exe,None,m,None,not sight,sight) for m in ('png','mp4')},not sight,sight)
    marks={name:set() for name in CAST}
    reasons=[]
    for name,pair in gaze.items():
        for media,groups in pair.items():
            for zone,entry in groups.items():
                if entry['delta']>0:
                    tick=entry['worst_tick']
                    marks[name].add(tick)
                    reasons.append([name,media,zone,tick])
    shape=[]
    for media,summary in losses.items():
        for case,ticks in summary['new_miss'].items():
            name=case.removesuffix('-cross')
            marks[name].update(ticks)
            shape.extend([case,media,t] for t in ticks)
    return dict(frames=n,gaze=len(reasons),shape=len(shape),focus=plan(exe,marks,n)),dict(gaze=reasons,shape=shape)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--frames',type=int,default=20)
    p.add_argument('--details',action='store_true')
    p.add_argument('--sight',action='store_true',help='inspect the corrected camera and lamps')
    p.add_argument('--gate',action='store_true')
    args=p.parse_args()
    if not 1<=args.frames<=60:
        p.error('expected 1 to 60 frames')
    exe=args.nex.resolve()
    if not args.gate:
        fixture(exe)
    out,reasons=inspect(exe,args.frames,args.sight)
    if args.details:
        out['reasons']=reasons
    print(json.dumps(out,separators=(',',':')))
    if args.gate and out['focus']:
        raise SystemExit(3)
