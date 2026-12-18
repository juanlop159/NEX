"""Standard library oracle for NEX prompt scheduling and attention weights."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    exe = Path(sys.argv[1]).resolve()
    source = Path(__file__).resolve().parents[1]/'tools/neural/temporal.nex'

    def run(count,n,strength,valid=True):
        r = subprocess.run([str(exe),'run',str(source),str(count),str(n),str(strength)],
                           capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=60)
        assert (r.returncode==0)==valid,(count,n,strength,r.stderr)
        if valid:
            a,b = r.stdout.splitlines()
            return [[float(v) for v in row.strip()[1:-1].split()] for row in (a,b)]

    for count,n,strength in ((2,4,0),(16,30,.85),(6,16,.58),(4,20,.5)):
        track,weights = run(count,n,strength)
        assert len(track)==count and len(weights)==n
        assert track[0]==0 and track[-1]==1 and all(x<y for x,y in zip(track,track[1:]))
        for j,actual in enumerate(track):
            u=j/(count-1)
            assert abs(actual-(3*u**2-2*u**3))<1e-14
        for k,actual in enumerate(weights):
            f=k/(n-1)
            expected = strength*(4*f if f<.25 else 1 if f<=.8 else .35+3.25*(1-f))
            assert abs(actual-expected)<1e-14
    for args in [(1,4,0),(17,4,0),(2,3,0),(2,31,0),(3.1,6,.2),(3,6.1,.2),
                 (3,6,-.01),(3,6,.851)]:
        run(*args,valid=False)
    print('PASS NEX temporal track, feature-sharing envelope, eight rejections')


if __name__=='__main__':
    main()
