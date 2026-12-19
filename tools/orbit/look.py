"""A shared, headless timeline for gaze, silhouette visibility, camera and score."""
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np

from mesh import HERE, m, w, require, plate, content, vector
from direction import packed, phrase
from worker import integer


def clock(nex,job,track=True):
    params={key:job[key] for key in ('distance','near','leave','degrees','lift','cuts','delay')}
    require(integer(params['distance'],6,32) and integer(params['near'],0,1) and
            integer(params['leave'],0,1) and integer(params['degrees'],26,38) and
            type(params['lift']) in (float,int) and -.095<=params['lift']<=.095 and
            integer(params['delay'],52,61),'fixation parameters')
    cuts=params['cuts']
    require(type(cuts) is list and len(cuts)==3 and all(integer(k,lo,hi) for k,lo,hi in
             zip(cuts,[77,139,205],[89,158,223])),'shot boundaries')
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'focus.json').write_text(packed(dict(params,track=int(track))))
        lines=subprocess.check_output([str(nex.resolve()),'run',str(HERE/'focus.nex')],cwd=d,
                                     env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=45).splitlines()
    rows=np.stack([vector(line,32) for line in lines])
    require(rows.shape==(280,32) and np.isfinite(rows).all() and np.array_equal(rows[:,25],np.arange(280))
            and np.all(abs(rows[:,1])<=job['degrees']) and np.all(rows[:,1]*rows[:,27]>=0)
            and np.all((rows[:,11]>=0)&(rows[:,11]<=1)),'clock range')
    for ray in (rows[:,5:8],rows[:,8:11]):
        require(np.max(abs((ray*ray).sum(1)-1))<1e-9 and np.all(ray[:,2]>.86),'eye ray outside aperture')
    return rows


def music(rows,job):
    # Keep the score constant for acting controls. The last note follows the ending.
    notes=phrase(14)
    shift=3 if job['place']=='pier' else 0
    for note in notes:
        note[1]+=shift
    for tick,midi,side in [(38,69,-.51),(57,74,-.24),(38+job['delay'],76,.48),
                           (57+job['delay'],72,.28),(193,67,-.23),(240,65 if job['leave'] else 69,.29)]:
        notes.append([tick,midi+shift,15,.137,side,-1])
    return dict(voice=job['voice'],rain=int(job['place']=='rail'),rail=int(job['place']=='rail'),
                frames=280,fps=20,seed=90431,pan=(rows[:,28]/1.4).tolist(),power=rows[:,18].tolist(),
                accent=34,notes=notes)
