"""Check projected focus coverage, transport and edge cases in both NEX engines."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

PROGRAM=Path(__file__).resolve().parents[1]/'tools/lumen/focus_cap.nex'
SAMPLE=struct.Struct('<3f')
VALUE=struct.Struct('<f')


def oracle(alpha,support,zone):
    # Evaluate the cubic as a Bezier curve with controls [0,0,1,1].
    t=min(1.,max(0.,(20*support-5)/7))
    cap=t**3+3*t*t*(1-t)
    return alpha*(1-zone)+min(alpha,cap)*zone


def check(exe,engine):
    def invoke(count,data,valid=True):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'focus.f32').write_bytes(data)
            dest=folder/'focus-out.f32'
            result=subprocess.run([exe,engine,PROGRAM,str(count)],cwd=tmp,timeout=30,
                                  env=dict(os.environ,NEX_NO_UPDATE='1'),capture_output=True)
            if not valid:
                assert result.returncode>0 and not dest.exists(),(engine,count,data[:24])
                return
            result.check_returncode()
            raw=dest.read_bytes()
            assert len(raw)==VALUE.size*count,(count,len(raw))
            return raw

    # A point beyond the cheek with partial participation, and the smallest packet.
    assert invoke(1,SAMPLE.pack(1,.21,.75))==VALUE.pack(.25)
    levels=[0.,.125,.25-2**-26,.25,.25+2**-25,.375,.425,.5,.60-2**-24,.60,.75,1.]
    points=[(a,s,z) for a in levels for s in levels for z in levels]
    rng=random.Random(226)
    points.extend((rng.random(),rng.random(),rng.random()) for _ in range(512))
    data=b''.join(SAMPLE.pack(*row) for row in points)
    raw=invoke(len(points),data)
    # Compare against values as transmitted, not the original binary64 inputs.
    values=[v for v, in VALUE.iter_unpack(raw)]
    peak=0.
    for row,out in zip(SAMPLE.iter_unpack(data),values,strict=True):
        a,s,z=row
        assert math.isfinite(out) and 0<=out<=a,(engine,row,out)
        if z==0 or s>=.60:
            assert out==a,(engine,row,out)
        error=abs(out-oracle(*row))
        assert error<=2**-25,(engine,row,out,error)
        peak=max(peak,error)

    # A rising alpha or source support cannot lower the retained focus.
    # Increasing the correction zone cannot raise it.
    n=len(levels)
    for stride,sign in ((n*n,1),(n,1),(1,-1)):
        for i in range(n**3):
            if (i//stride)%n<n-1:
                assert sign*(values[i+stride]-values[i])>=0,(engine,i,stride)

    good=SAMPLE.pack(.8,.4,.1)
    bad=[(0,b''),(-1,b''),(1.5,good+b'0'*6),(278785,good*278785),
         (2,good),(1,good+b'!')]
    for channel in range(3):
        for invalid in (-.01,1.01,math.inf,math.nan):
            row=[.5,.5,.5]
            row[channel]=invalid
            bad.append((2,good+SAMPLE.pack(*row)))
    for count,blob in bad:
        invoke(count,blob,valid=False)
    print(json.dumps(dict(engine=engine,samples=len(points)+1,peak=peak,rejected=len(bad))))
    return raw


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve()
    assert check(exe,'run')==check(exe,'interpret')
