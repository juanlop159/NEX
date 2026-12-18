"""Portable depth, correspondence and occlusion checks. Standard library only."""
import math
import os
from pathlib import Path
import subprocess
import sys


def run(exe):
    source = Path(__file__).resolve().parents[1]/'tools/neural/head.nex'
    def project(t,start=0,finish=-90,fail=False):
        args = [384,384,t,192,192,80,start,192,192,80,finish]
        p = subprocess.run([str(exe),'run',str(source),*map(str,args)],capture_output=True,
                           timeout=30,env=dict(os.environ,NEX_NO_UPDATE='1'))
        if fail:
            assert p.returncode and b'assertion failed' in p.stderr
            return
        assert p.returncode==0,p.stderr
        rows = []
        for line in p.stdout.splitlines():
            assert line.startswith(b'[') and line.endswith(b']')
            cells = list(map(float,line[1:-1].split()))
            assert len(cells)==96*7 and all(map(math.isfinite,cells))
            row = [cells[j:j+7] for j in range(0,len(cells),7)]
            for px in row:
                assert px[4] in (0,1) and px[5] in (0,1)
                assert (2<px[6]<6) if px[6] else not any(px)
            rows.append(row)
        assert len(rows)==96
        return rows

    front,side = project(0),project(1)
    # At eye level, the source at -90 must hide the far eye only.
    assert front[48][38][4:6]==[1,0] and front[48][58][4:6]==[1,1]
    def left(y):
        return next(i for i,p in enumerate(side[y]) if p[6])
    assert left(58)+3<min(left(48),left(66))  # nose projects ahead of orbit and lips
    for j,grid in enumerate((front,side)):
        for y,row in enumerate(grid):
            for x,p in enumerate(row):
                if p[6]:
                    assert p[4+j] and abs(p[2*j]-(4*x+2))<.32 and abs(p[1+2*j]-(4*y+2))<1e-8
    mid,mirror,reverse = project(.5),project(.5,0,90),project(.5,-90,0)
    flags = set()
    for y,row in enumerate(mid):
        for x,p in enumerate(row):
            if not p[6]:
                continue
            q,r = mirror[y][-1-x],reverse[y][x]
            flags.add(tuple(p[4:6]))
            assert all(abs(a-b)<1e-8 for a,b in zip(p,[384-q[0],q[1],384-q[2],*q[3:]]))
            assert p==[r[2],r[3],r[0],r[1],r[5],r[4],r[6]]
    assert flags.issuperset({(1,1),(0,1),(1,0)})
    project(-.01,fail=True)
    project(1.01,fail=True)
    project(.5,finish=-91,fail=True)
    print('PASS NEX head: 5 projections, visibility, nose, self-map, mirror, reversal, 3 rejections')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    run(Path(sys.argv[1]).resolve())
