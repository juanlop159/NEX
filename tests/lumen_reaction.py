"""Automatic gaze ownership and strict, unmodified explicit cue semantics."""
import argparse
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
actor=runpy.run_path(str(ROOT/'actuar'))
from fixation import parse,resolve
from chart import control,digest


def score(nex,folder,rows,role,tick,text,mode):
    opts=argparse.Namespace(mirada=text,reflejo=None)
    parse(argparse.ArgumentParser(),opts)
    # Point marks use the explicit 3D table, not the shorthand "cerca" flag.
    assert opts.mirada['points']==[[3 if role==0 else -3,0,8]]*len(opts.mirada['events'])
    return resolve(nex,folder,rows,role,tick*2400,opts.mirada,mode)['score']


def timeline():
    rows=np.zeros((280,27))
    for shot,(lo,hi) in enumerate(zip([0,82,146,211],[82,146,211,280])):
        rows[lo:hi,0]=shot%2
        rows[lo:hi,26]=shot
    return rows


def check(nex,folder):
    ok=refused=0
    for mode in ('run','interpret'):
        for tick,closed,role,center in [
                (0,[],0,10),(57,[],0,57),(63,[63],0,62),(70,[69,70,71],0,68),
                (76,[],0,71),(81,[],0,71),(82,[],1,92),(83,[92],1,93),
                (102,[],1,102),(132,[131,132,133,134],1,130),(145,[],1,135)]:
            rows=timeline()
            rows[closed,11]=.5
            strings,info=actor['automatic'](nex,rows,tick*2400,mode)
            assert (info['role'],info['center'],info['accent'])==(role,center,tick)
            if tick==57:
                assert strings==(actor['LEAD'],actor['REPLY'])
            for person,start in [(0,146),(1,211)]:
                result=score(nex,folder,rows,person,tick,strings[person],mode)
                want=[[start,start+20,0,65]]
                if person==role:
                    want.insert(0,[center-10,center+10,0,100])
                assert result==want,(result,want)
            ok+=1
        # A user's explicit lead cue across the cut must still be rejected.
        try:
            score(nex,folder,timeline(),0,82,actor['LEAD'],mode)
        except ValueError:
            refused+=1
        else:
            raise AssertionError('accepted an explicit cue for the absent actor')
        malformed=timeline()
        malformed[60,26]=3
        closed=timeline()
        closed[10:72,11]=.9
        for rows,sample in [(malformed,0),(timeline(),1),(timeline()[:-1],0),
                            (timeline(),-2400),(timeline(),146*2400),(closed,57*2400)]:
            try:
                actor['automatic'](nex,rows,sample,mode)
            except ValueError:
                refused+=1
            else:
                raise AssertionError('expected an invalid score')
    return dict(engines=2,placements=ok,refused=refused)


def film(nex,scene,show):
    source=scene/'scene/control'
    ref,_,rows,cue=control(nex,source)
    performance=json.loads((show/'final/result.json').read_bytes())
    h=performance['identity']
    eye=show/'ojos/turn/result.json'
    assert h['eyes']==digest(eye) and h['original']==digest(source/'result.json')
    assert h['script']==digest(ROOT/'actuar')
    q=json.loads(eye.read_bytes())['identity']['continuity']
    assert q['parent']==digest(scene/'turn/result.json')
    reaction=h['reaction']
    assert reaction['program']==digest(ROOT/'tools/lumen/reaction.nex')
    beat=cue['accent']
    assert beat==reaction['accent']==82 and reaction['center']==92 and reaction['role']==1
    assert q['fixation']['score']==[[146,166,0,65]]
    assert q['response']['fixation']['score']==[[82,102,0,100],[211,231,0,65]]
    assert np.all(rows[82:103,0]==1) and rows[81,0]==0 and rows[92,11]<=.04
    assert performance['audio']['accent_sample']==ref['audio']['accent_sample']==196800
    for stem,sha in ref['audio']['stems'].items():
        assert sha==digest(show/'final'/(stem+'.wav'))
    return reaction


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--slow',nargs=2,type=Path,metavar=('SET','ACTUAR'))
    args=p.parse_args()
    exe=args.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        report=check(exe,Path(tmp))
    if args.slow:
        report['film']=film(exe,*args.slow)
    print(json.dumps(report))
