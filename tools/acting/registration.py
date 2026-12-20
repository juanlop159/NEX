"""Optional two-eye optical registration, after validating the original neural assets."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from render import vector
from worker import require

PROGRAM=Path(__file__).with_name('iris.nex')


def register(nex,portrait,rig,style,alignment):
    # The original aperture is part of the pose, depth and location contracts.
    # Only the light pipeline may see the corrected boxes.
    boxes=rig['eyes']
    eyes=style['eyes']
    report=dict(version='nex-iris/1',status='chromatic',applied=False,
                candidates=[],apertures=boxes,centres=eyes)
    if alignment['applied']:
        return rig,style,report
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        (work/'subject.png').write_bytes(portrait.read_bytes())
        (work/'pair.json').write_text(json.dumps([boxes,eyes],allow_nan=False))
        data=subprocess.check_output([nex,'run',PROGRAM],cwd=work,timeout=30).splitlines()
    require(len(data)==3 and data[2] in (b'0',b'1'),'unexpected iris fit')
    candidates=[vector(row,6).tolist() for row in data[:2]]
    require(np.isfinite(candidates).all(),'invalid optical measurement')
    report['candidates']=candidates
    if data[2]==b'0':
        report['status']='inconclusive'
    elif all(np.hypot(cx-x,cy-y)<.60*r for (cx,cy,*_),(x,y,r) in zip(candidates,eyes,strict=True)):
        report['status']='within_radius'
    else:
        centres=[row[:3] for row in candidates]
        apertures=[]
        for (cx,cy,_),(x,y,w,h,t) in zip(centres,boxes,strict=True):
            # Recenter the lamp and pupil together. Leave a residual offset
            # from the lid midpoint so the iris can look off-axis.
            apertures.append([x+.82*(cx-x),y+.60*(cy-y),w,h,t])
        report.update(status='bilateral',applied=True,centres=centres,apertures=apertures)
        return dict(rig,eyes=apertures),dict(style,eyes=centres),report
    return rig,style,report
