"""Test the NEX fly loft, exposure, occlusion and CLI before fetching models."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from acting_movie import ROOT
from stage_light import Stage,coverage,score


def check(exe):
    tick=np.linspace(-1,1,160)
    rays=np.array([1.34*tick,-.44+.24*np.cos(tick),
                   np.sin(np.pi*tick)**2,.4+tick*.1,18*tick]).T
    rays[[0,-1],2]=0.
    rays[20,:4]=rays[139,:4]
    folds,keys=score(exe,rays)
    other,lights=score(exe,rays,'interpret')
    assert np.allclose(folds,other,rtol=0,atol=1e-6)
    assert np.allclose(keys,lights,rtol=0,atol=1e-12)
    rays3=np.c_[rays[:,:2],np.full(160,.87)]
    direction=rays3/np.linalg.norm(rays3,axis=1)[:,None]
    assert np.allclose(keys[:,1:3],direction[:,[0,2]],rtol=0,atol=1e-12)
    assert np.allclose(folds[:,3],np.exp(.042*(folds[:,0]-16)),rtol=0,atol=2e-7)
    assert np.ptp(folds[:,1])>1 and np.ptp(folds[:,0])>12
    rejected=[]
    for bad in (np.zeros((512,512,3),np.uint8),np.full((512,512,3),255,np.uint8),
                np.full((512,512,3),[215,200,125],np.uint8)):
        try:
            coverage(bad)
        except ValueError as error:
            rejected.append(str(error))
        else:
            raise AssertionError('unsupported studio')
    for j,value in enumerate((1.5,-.55,1.01,.29,-21)):
        invalid=rays.copy()
        invalid[55,j]=value
        try:
            score(exe,invalid)
        except subprocess.CalledProcessError:
            rejected.append('bad light '+str(j))
        else:
            raise AssertionError('accepted bad light')
    rgb=np.full((512,512,3),198,np.uint8)
    rgb[71:352,81:428]=[149,72,29]
    rgb[352:446,187:200]=12
    for span,left,top in ((512,384,4),(640,0,136),(896,0,0)):
        setup=dict(span=span,left=left,top=top)
        stage=Stage(rgb,setup,folds,keys)
        dark=stage.paint(0).copy()
        bright=stage.paint(40)
        assert bright.shape==(504,896,3) and np.isfinite(bright).all()
        assert dark.min()>=0 and np.all(bright>=dark) and (bright-dark).max()>.1
        assert np.array_equal(stage.paint(20),stage.paint(139)) # yaw is not light
        assert np.array_equal(stage.paint(159),dark) and np.array_equal(stage.paint(0),dark)
    for opt in ('-s','--reloj'):
        answer=subprocess.run([ROOT/'plano','unread','--nex',exe,'-j',opt],capture_output=True)
        assert answer.returncode==2 and b'choose a stage' in answer.stderr
        rejected.append(opt)
    print(json.dumps(dict(columns=len(folds),ticks=len(keys),engines=2,cameras=3,rejected=len(rejected))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    check(p.parse_args().nex.resolve())
