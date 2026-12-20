"""Follow each measured eye with a virtual reflector in the wide camera."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from panorama import require,vector

PROGRAM=Path(__file__).with_suffix('.nex')


def solve(exe,boxes,rows,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'bounce.json').write_text(json.dumps([boxes,rows],allow_nan=False))
        lines=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=60).splitlines()
    data=np.stack([vector(line,14) for line in lines]).reshape(-1,2,7)
    require(len(data)==len(rows) and np.isfinite(data).all() and
            (data[:,:,2:4]>0).all() and np.all((data[:,:,4:]>=0)&(data[:,:,4:]<=.95)),
            'invalid eye clock')
    return data


class Bounce:
    def __init__(self,view):
        head=view.model.head
        boxes=[]
        for (x,y,w,h,roll),(_,_,r) in zip(view.eyes,view.doc['iris']['centres'],strict=True):
            near=((head.x-x)/w)**2+((head.y-y)/(1.5*h))**2<1
            require(near.sum()>=8,'insufficient orbital geometry')
            normal=head.normal[near].mean(0,dtype=np.float64)
            length=np.linalg.norm(normal)
            require(length>.5,'ambiguous orbital normal')
            boxes.append([w,roll,r,*(normal/length).tolist()])
        # Degree zero of the irradiance projection is 3/32 times the
        # scene-linear mean. The complete timeline also exists for stills.
        room=np.clip(view.ambient.coeff[:,:,0]/.09375,0,1)
        rows=np.column_stack((view.turns,view.poses[:,:2],view.signals[:,:3],room))
        self.rays=solve(view.exe,boxes,rows.tolist())
        self.info=dict(version='nex-bounce/1',frames=view.n,
                       clock=hashlib.sha256(self.rays.astype('<f8').tobytes()).hexdigest())
