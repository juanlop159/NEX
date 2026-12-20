"""Recover the yaw-only chart of a projected head with both NEX engines."""
import argparse
from cmath import rect
import json
from math import isfinite,radians
import os
from pathlib import Path
import struct
import subprocess
import tempfile

PROGRAM=Path(__file__).resolve().parents[1]/'tools/lumen/pivot.nex'
POINT=struct.Struct('<4f')
DELTA=struct.Struct('<2f')


def project(yaw,pitch,tilt):
    # Forward projection of gain-one vertices from axis/volume.py. Complex
    # rotations avoid using the kernel's inverse as its own reference.
    data=bytearray()
    expected=[]
    for x,y,z in ((-.61,1.18,.22),(.17,.98,.87),(.32,1.42,-.18),(0.,.42,0.)):
        side=complex(x,z)*rect(1,-radians(yaw))
        nod=complex(y-.42,side.imag)*rect(1,-radians(pitch))
        view=complex(side.real,nod.real)*rect(1,radians(tilt))
        for weight in (0.,.125,.5,1.):
            data.extend(POINT.pack(view.real,.42+view.imag,nod.imag,weight))
            expected.append((weight*(side.real-view.real),weight*(y-.42-view.imag)))
    return data,expected


def check(exe,mode):
    def invoke(n,pitch,tilt,data,valid=True):
        with tempfile.TemporaryDirectory() as dir_name:
            root=Path(dir_name)
            (root/'pivot.f32').write_bytes(data)
            out=root/'pivot-out.f32'
            cmd=[exe,mode,PROGRAM,str(n),str(pitch),str(tilt)]
            result=subprocess.run(cmd,cwd=root,env=dict(os.environ,NEX_NO_UPDATE='1'),
                                  capture_output=True,timeout=120 if n==69696 else 30)
            if valid:
                result.check_returncode()
                assert out.stat().st_size==n*DELTA.size
                return out.read_bytes()
            assert result.returncode>0 and not out.exists(),cmd

    poses=[(-27.46,5.88,.11),(-27.38,-.206,.939),(31,-9,13),
           (90,0,0),(-90,0,42),(0,-32,0),(0,90,-90),(0,-90,90)]
    outputs=[]
    peak=0.
    for yaw,pitch,tilt in poses:
        data,expected=project(yaw,pitch,tilt)
        raw=invoke(len(expected),pitch,tilt,data)
        outputs.append(raw)
        actual=list(DELTA.iter_unpack(raw))
        for i,((du,dv),(x,y)) in enumerate(zip(actual,expected)):
            assert isfinite(du) and isfinite(dv)
            if i%4==0 or pitch==tilt==0:
                assert du==dv==0
            # Allow input and output rounding to binary32 on this unit rig.
            err=max(abs(x-du),abs(y-dv))
            assert err<2e-7,(yaw,pitch,tilt,i,err)
            peak=max(peak,err)
        if pitch or tilt:
            assert max(abs(u)+abs(v) for u,v in actual)>.001
    # Identical screen position, different depths. A 2D correction cannot pass.
    pair=b''.join(POINT.pack(.25,.75,d,1) for d in (-.5,.5))
    a,b=DELTA.iter_unpack(invoke(2,30,0,pair))
    assert a[0]==b[0]==0 and abs(a[1]-b[1]-.5)<3e-8
    point=POINT.pack(-8,8,8,1)
    assert DELTA.unpack(invoke(1,0,0,point))==(0,0)
    # Exercise every sample of the 352 x 198 viewport, including its last row.
    assert invoke(69696,30,0,pair*34848)==(DELTA.pack(*a)+DELTA.pack(*b))*34848
    bad=[(0,0,0,b''),(69697,0,0,point*69697),(1.5,0,0,point),
         (1,90.01,0,point),(1,0,-90.01,point),(1,0,0,point[:-1]),(1,0,0,point+b'!')]
    for i,v in ((0,-8.01),(1,8.01),(2,-8.01),(3,-.01),(3,1.01),(0,float('nan')),(3,float('inf'))):
        row=[0,1,.5,1]
        row[i]=v
        bad.append((2,7,-3,point+POINT.pack(*row)))
    for case in bad:
        invoke(*case,valid=False)
    print(json.dumps(dict(engine=mode,poses=len(poses),viewport=69696,peak=peak,rejected=len(bad))))
    return outputs


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve()
    assert check(exe,'run')==check(exe,'interpret')
