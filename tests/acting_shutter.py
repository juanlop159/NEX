"""Decision tests independent of weights, a portrait, or the camera process."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from shutter import select,windows,PROGRAM
from delivery import low_contrast


def row(t,*,lid=0,pose=0,speed=0,edge=16,span=85,clip=0):
    return [t,lid,pose,speed,edge,span,clip,16,85,0]


def test(exe):
    cases=[
        ([row(-1),row(0),row(1)],1),                         # centre
        ([row(-1,edge=16.2),row(0)],1),                       # tiny gain
        ([row(-1),row(0,edge=6)],0),                          # one dim eye
        ([row(-1,edge=3),row(0,lid=.5),row(2)],2),           # closure
        ([row(-2,pose=3),row(0,edge=1)],1),                   # wrong pose
        ([row(-1,speed=3),row(0,span=64)],1),                 # turn
        ([row(-1),row(0,clip=.4)],0),                         # glare
        ([row(-1),row(0,lid=.25),row(1)],0),                  # stable tie
        ([row(-8),row(0,lid=1),row(5,lid=.3)],0),            # at limit
        ([row(0,lid=1)],0),                                   # review
    ]
    bad=[[],[row(1)],[row(0),row(0)],[row(0),row(-1)],[row(0),row(9)],
         [row(-.5),row(0)],[row(0)[:-1]],[row(0,lid=2)],[row(0,clip=-1)],
         [row(0,edge=256)],[row(0,speed=-1)],[row(0,pose=91)]]
    for mode in ('run','interpret'):
        for start in (0,7):
            group=cases[start:start+7]
            assert select(exe,[c[0] for c in group],mode)==[c[1] for c in group]
        with tempfile.TemporaryDirectory() as td:
            for payload in [[],[[row(0)]]*8,*[[r] for r in bad]]:
                (Path(td)/'eyes.json').write_text(json.dumps(payload))
                p=subprocess.run([exe,mode,PROGRAM],cwd=td,capture_output=True,timeout=15)
                assert p.returncode and not p.stdout,(mode,payload)
    assert list(windows(160,[0,5,15,159],[4,12]))==[
        [0,1,2],list(range(4,11)),list(range(12,24)),list(range(151,160))]
    assert list(windows(280,[0,1,2],[1,2]))==[[0],[1],list(range(2,11))]
    for left,right,expected in [(53.75,86.8,True),(84,49,True),(54,54,True),(55,90,False),
                                (52,80,False),(52,79,False),(90,90,False)]:
        r=row(0,span=left)
        r[8]=right
        assert low_contrast([r],0) is expected
    print(json.dumps(dict(contrast_tests=7,cases=len(cases),refusals=len(bad)+2,engines=2,window_tests=2)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    test(Path(sys.argv[1]).resolve())
