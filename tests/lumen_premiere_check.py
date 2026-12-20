"""Check Estreno selection and CLI guards without a cast, neural weights or media."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
SELECT=ROOT/'tools/lumen/premiere.nex'
ENV=dict(os.environ,NEX_NO_UPDATE='1',PYTHONDONTWRITEBYTECODE='1')
CUTS=(0,47,130,201,280)


def timeline(cuts=CUTS,blink=0):
    # Shot, blink, yaw, expression, light, response, edit strength.
    return [[s,blink,0,0,0,0,0] for s,(lo,hi) in enumerate(zip(cuts,cuts[1:]))
            for _ in range(lo,hi)]


def cases():
    # Each shot has exactly one positive signal. Move the accent and the
    # edited still independently without reproducing any scoring weights.
    for accent,edit in [(21,241),(33,241),(33,223)]:
        rows=timeline()
        rows[91][5]=1
        rows[163][3]=1
        rows[edit][6]=1
        yield rows,accent,[accent,91,163,edit]

    # Both three-frame margins are inclusive at the first legal exposure.
    # Give every excluded frame a stronger edit signal than the legal one.
    for right in (False,True):
        rows=timeline()
        want=[]
        for lo,hi in zip(CUTS,CUTS[1:]):
            k=hi-4 if right else lo+3
            want.append(k)
            rows[k][6]=.5
            for j in (*range(lo,lo+3),*range(hi-3,hi)):
                rows[j][6]=1
        yield rows,want[0],want

    # Only the second three-frame window in each shot stays open throughout.
    for offset in (-1,0,1):
        rows=timeline(blink=1)
        want=[]
        for lo in CUTS[:-1]:
            for center in (lo+9,lo+24):
                for k in range(center-1,center+2):
                    rows[k][1]=.049
            rows[lo+9+offset][1]=.05
            rows[lo+9][6]=1
            want.append(lo+24)
        yield rows,9,want

    # Neither engine should output even a partial selection on invalid input.
    yield timeline()[:-1],21,None
    yield timeline(),-1,None
    yield timeline(),280,None
    yield timeline(),14.5,None
    for field,value in [(1,-.1),(6,1.1),(0,2)]:
        invalid=timeline()
        invalid[3][field]=value
        yield invalid,21,None
    yield timeline((0,47,130,136,280)),21,None
    yield timeline((0,47,130,280)),21,None
    closed=timeline()
    for row in closed[CUTS[1]:CUTS[2]]:
        row[1]=1
    yield closed,21,None
    invalid=timeline()
    invalid[100][0]=4
    yield invalid,21,None


def selection(nex,tmp):
    passed=rejected=0
    for i,(rows,accent,want) in enumerate(cases()):
        (tmp/'premiere.json').write_text(json.dumps(dict(frames=rows,accent=accent)))
        for engine in ('run','interpret'):
            p=subprocess.run([nex,engine,SELECT],cwd=tmp,env=ENV,text=True,
                             capture_output=True,timeout=30)
            detail=(i,engine,p.returncode,p.stdout,p.stderr)
            if want is None:
                assert p.returncode>0 and not p.stdout and 'assertion failed' in p.stderr,detail
                rejected+=1
            else:
                assert p.returncode==0 and not p.stderr,detail
                assert p.stdout.splitlines()==['['+' '.join(map(str,want))+']'],detail
                passed+=1
    return dict(engines=2,accepted=passed,rejected=rejected)


def manual(nex,tmp):
    # Stop at the delivery boundary. lumen_estreno.py checks actual files.
    class Parsed(Exception):
        pass
    def stop(args,*unused):
        raise Parsed(args.frames)
    argv=[str(ROOT/'estreno'),str(tmp/'set'),str(tmp/'acting'),'--frames','279,000,57',
          '--nex',str(nex),'-o',str(tmp/'ordered')]
    with patch.object(sys,'argv',argv),patch.object(sys,'path',sys.path.copy()), \
         patch.dict(sys.modules,premiere=SimpleNamespace(deliver=stop)),patch.dict(os.environ,ENV):
        try:
            runpy.run_path(argv[0],run_name='__main__')
        except Parsed as e:
            assert e.args==([279,0,57],),e.args
        else:
            raise AssertionError('missing manual selection')


def cli(nex,tmp):
    for name in ('set','acting','cache','weights','occupied'):
        (tmp/name).mkdir()
    (tmp/'occupied/keep').write_bytes(b'original')
    def snapshot():
        return {p:p.read_bytes() if p.is_file() else None for p in tmp.rglob('*')}
    before=snapshot()
    manual(nex,tmp)
    assert snapshot()==before

    def invoke(*args,reason=None):
        p=subprocess.run([sys.executable,ROOT/'estreno',*args,'--nex',nex,'--cache','cache',
                          '--weights','weights'],cwd=tmp,env=ENV,text=True,capture_output=True,timeout=60)
        assert snapshot()==before,args
        assert 'Traceback' not in p.stderr,p
        if reason:
            assert p.returncode>0 and not p.stdout and reason in p.stderr,p
        else:
            assert p.returncode==0 and not p.stderr,p
            return json.loads(p.stdout)

    line='Nai Eli tren'
    plan=invoke(line)
    assert plan['pair']==['nai','eli'] and plan['frames']==280 and plan['max_unet']>0
    reuse=['set','acting','-o','kit']
    bad=[
        ([line,'--cpu',str(plan['max_unet']-1),'-o','project'],'budget'),
        ([line,'--cpu',str(plan['max_unet']),'-o','project'],'verified decoder'),
        ([line,'--master'],'require -o'),
        ([*reuse,'--natural'],'without render flags'),
        ([*reuse,'--solapa'],'without render flags'),
        ([*reuse,'--cpu','0'],'without render flags'),
        (['missing','acting','-o','kit'],'existing inputs'),
        (['set','acting','missing','-o','kit'],'existing inputs'),
        (['set','acting','-o','occupied'],'new output'),
        (['set','acting','-o','set/kit'],'new output'),
        ([*reuse,'--frames','01,1'],'distinct frames'),
        ([*reuse,'--frames','280'],'distinct frames'),
        ([*reuse,'--frames','0,'],'comma-separated'),
        (reuse,'expected completed passes')]
    for args,reason in bad:
        invoke(*args,reason=reason)
    return dict(plan=plan,cli_refusals=len(bad),manual_order=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    nex=parser.parse_args().nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        report=selection(nex,Path(tmp))
        report.update(cli(nex,Path(tmp)))
        print(json.dumps(report,separators=(',',':')))
