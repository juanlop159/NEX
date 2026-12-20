"""Test the jaw support against the original shell and optional full Faro renders."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from lumen_eyes import HERE,audio,digest
from lumen_rgb import receipt,raw
from chart import Mesh,m
from jaw import JawMesh,weights,programs


def rig(exe,plate):
    info=m.manifest(plate)['info']
    mesh=Mesh(exe,info)
    x,y=mesh.rig['mouth'][:2]
    _,lip=mesh.local(x+info['offset']*8,y)
    return mesh,lip


def check(exe):
    plates=sorted((HERE/'vera/cast').glob('plate-*/plate.json'))
    assert len(plates)==2
    for plate in plates:
        mesh,lip=rig(exe,plate)
        original=mesh.gain.copy()
        for value in [0,35,100]:
            gain=weights(exe,lip,mesh.gain,value)
            assert np.array_equal(gain,weights(exe,lip,mesh.gain,value,'interpret'))
            assert np.array_equal(mesh.gain,original)
            y=mesh.py-lip
            fixed=(y<=.20)
            assert np.array_equal(gain[fixed],original[fixed])
            jaw=(y>.20)&(y<=.69)
            assert jaw.any()
            np.testing.assert_allclose(gain[jaw],original[jaw]+(1-original[jaw])*value/100,rtol=0,atol=1e-14)
            assert np.all(np.diff(gain[y>0])<=0)
            proxy=JawMesh(mesh,gain)
            assert np.array_equal(mesh.gain,proxy.gain)
            for angle in [-39.,0.,31.]:
                x,z,_,_=proxy.rotate(angle)
                old=mesh.rotate(angle)
                if angle==0 or value==0:
                    assert np.array_equal(x,old[0]) and np.array_equal(z,old[1])
                assert np.array_equal(x[fixed],old[0][fixed])
                assert np.array_equal(z[fixed],old[1][fixed])
                if value==100:
                    a=np.deg2rad(angle)
                    matrix=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
                    target=matrix@np.array([mesh.x[jaw].ravel(),mesh.z[jaw].ravel()])
                    np.testing.assert_allclose([x[jaw].ravel(),z[jaw].ravel()],target,rtol=0,atol=1e-14)
                # The material coverage must still use the unmodified rest chart.
                px,py=mesh.screen(np.zeros_like(mesh.py[:,None]),mesh.py[:,None])
                assert np.array_equal(mesh.rays(px,py,angle,31)[-1],proxy.rays(px,py,angle,31)[-1])
    for mode in ['run','interpret']:
        for lip,value in [(.4,30),(1.65,30),(1,-1),(1,33.5),(1,101)]:
            try:
                weights(exe,lip,mesh.gain,value,mode)
            except subprocess.CalledProcessError:
                continue
            raise AssertionError('accepted invalid jaw parameters')
    return dict(plates=2,engines=2,angles=3,amounts=3,rejected=10)


def audit(exe,root,neutral,active,checkpoint):
    ref=receipt(root)
    off,on=receipt(neutral),receipt(active)
    subject=on['identity']['role']
    assert subject in (0,1) and on['identity']['amount']==100
    assert off['identity']==dict(on['identity'],amount=0,rings=off['identity']['rings'])
    assert off['identity']['rings']!=on['identity']['rings']
    assert on['identity']['programs']==programs() and on['identity']['source']==digest(root/'result.json')
    assert on['identity']['original']==ref['identity'] and ref['identity']['nex']==digest(exe)
    assert off['frames']==ref['frames']
    if checkpoint:
        progress=m.manifest(checkpoint)
        assert progress['identity']==on['identity'] and progress['frames']==on['frames'][:57]
        assert [(r['first'],r['count']) for r in on['runs']]==[(0,57),(57,223)]
    for job,doc in [(neutral,off),(active,on)]:
        assert all(r['unet']==0 for r in doc['runs'])
        for stem,sha in ref['audio']['stems'].items():
            assert digest(job/(stem+'.wav'))==sha==digest(root/(stem+'.wav'))
        assert doc['audio']['accent_sample']==ref['audio']['accent_sample']
        assert doc['audio']['lufs']==ref['audio']['lufs']
        assert digest(job/'film.mp4')==doc['exports']['film.mp4']
        assert audio(job/'film.mp4')==audio(root/'film.mp4')
    report=dict(changed=0,other=0,front=0,first_row=396,changed_pixels=0)
    for k,frame in enumerate(ref['frames']):
        a=raw(root,ref,k)
        assert np.array_equal(a,raw(neutral,off,k))
        b=raw(active,on,k)
        assert on['frames'][k]['role']==frame['role'] and on['frames'][k]['yaw']==frame['yaw']
        mask=(a!=b).any(-1)
        if frame['role']!=subject:
            assert not mask.any() and frame==on['frames'][k]
            report['other']+=1
        elif frame['yaw']==0:
            assert not mask.any()
            report['front']+=1
        if mask.any():
            report['first_row']=min(report['first_row'],int(np.nonzero(mask)[0].min()))
            report['changed_pixels']+=int(mask.sum())
            report['changed']+=1
    # This image-space bound applies only to the published Mara framing.
    if ref['identity']['take']['job']['pair']==['mara','eli'] and subject==0:
        assert report['first_row']>220 and min(report['other'],report['front'],report['changed'])>0
    return report


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--jobs',nargs=3,type=Path,metavar=('CONTROL','ZERO','FULL'))
    p.add_argument('--checkpoint',type=Path)
    a=p.parse_args()
    exe=a.nex.resolve()
    out=check(exe)
    if a.jobs:
        out.update(audit(exe,*a.jobs,a.checkpoint))
    print(json.dumps(out,separators=(',',':')))
