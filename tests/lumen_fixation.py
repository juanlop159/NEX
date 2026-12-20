"""Check a directed look against forward mesh rotations, without a face detector."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes import HERE, reject
from cap import chief, DEPTH, INDEX
from fixation import options, parse, setup
from continuity import ENV
from lumen_cornea import project


def rotate(i,j,theta):
    matrix=np.eye(3)
    matrix[i,i]=matrix[j,j]=np.cos(theta)
    matrix[j,i]=np.sin(theta)
    matrix[i,j]=-matrix[j,i]
    return matrix


def scene():
    k=np.arange(32)
    rows=np.zeros((len(k),55))
    rows[:,0]=k>=16
    rows[:,1]=39*np.sin(k*.49)
    rows[:,34]=15*np.sin(k*.23)
    rows[:,35]=-15*np.sin(k*.77)
    rows[:,16]=1.5*np.sin(k*.39)
    rows[:,17]=-.9*np.cos(k*.31)
    rows[:,18]=k/31
    rows[:,52]=np.sin(k*.61)
    rows[0,17]=0
    # Independent left and right rays to a common target in head units.
    for j in range(2):
        v=np.column_stack((.8*np.sin(k*.51)+.5-j,.24*np.cos(k*.41),7+.5*np.sin(k)))
        rows[:,44+3*j:47+3*j]=v/np.linalg.norm(v,axis=1)[:,None]
    return rows


def check(exe,tmp,rows,roll,angles,role,first,last):
    x,y=120*np.array([np.cos(roll),np.sin(roll)])
    rig={'eyes':[[180,200,25,8,roll+angles[0]],[180+x,200+y,22,9,roll+angles[1]]]}
    cue=dict(start=first,stop=last,reflection=100)
    original=rows.copy()
    results=[]
    for mode in ('run','interpret'):
        gaze,lights,residual,weights=setup(exe,tmp,rows,rig,role,cue,mode)
        controls=chief(exe,tmp,rig,gaze,mode=mode,angles=residual)
        results.append((gaze,lights,residual,weights,controls))
        assert np.array_equal(original,rows)
    for a,b in zip(*results,strict=True):
        assert np.array_equal(a,b)
    assert np.array_equal(gaze[:,:44],rows[:,:44]) and np.array_equal(gaze[:,50:],rows[:,50:])
    assert np.array_equal(controls[:,:,:3],gaze[:,44:50].reshape(-1,2,3))
    np.testing.assert_allclose(residual,angles,rtol=0,atol=1.e-14)
    # Exact quintic samples at 0, 1/4, 1/2, 3/4 and 1. Endpoints are inclusive.
    expected=np.zeros(len(rows))
    if first>=0:
        expected[first:last+1]=1
        edge=[0,53/512,.5,459/512]
        expected[first:first+4]=edge
        expected[last-3:last+1]=edge[::-1]
    assert np.array_equal(weights,expected)
    view=np.array([0.,0.,1.])
    maximum=error=0.
    back=0
    for k,row in enumerate(rows):
        yaw,pitch,tilt=np.deg2rad(row[[1,34,35]])
        # Construct the *forward* map of a displacement in Body.project
        # followed by Mesh.screen. Translations cancel for directions.
        head=rotate(0,1,roll)@rotate(0,1,tilt)@rotate(2,1,pitch)@rotate(2,0,yaw)
        for j,ctrl in enumerate(controls[k]):
            eye=head@rotate(0,1,angles[j])
            src=head@row[44+3*j:47+3*j]
            target=(1-expected[k])*src+expected[k]*view
            target/=np.linalg.norm(target)
            maximum=max(maximum,float(np.linalg.norm(eye@ctrl[:3]-target)),
                        float(np.linalg.norm(eye@ctrl[3:6]-view)))
            if expected[k]==1:
                assert np.linalg.norm(ctrl[:3]-ctrl[3:6])<1.e-13
            hit=project(ctrl[None,6:],ctrl,DEPTH,INDEX)[0]
            assert hit[5]>0
            error=max(error,float(np.linalg.norm(hit[:2])))
        # Independent stage-space directions, intrinsic strengths and widths.
        fog=abs(row[52])
        stage=[(np.array([row[16],row[17],.87]),(.18+.82*row[18])*np.exp(-.31*fog)),
               (np.array([1.63,-.66,.54]),.33+.22*fog)]
        for j,(lamp,power) in enumerate(stage):
            direction=lights[k,j,:3]
            norm=np.linalg.norm(lamp)
            maximum=max(maximum,float(np.linalg.norm(head@direction-lamp/norm)))
            facing=(head@view)@(lamp/norm)
            back+=int(facing<0)
            flux=power*(.12+.88*max(0,facing))
            width=(.043+.026*fog+.033*j)/norm
            np.testing.assert_allclose(lights[k,j,3:],[flux,width],rtol=0,atol=1.e-13)
    assert maximum<1.e-13 and error<1.e-8 and back>0
    return maximum,error


def invalid(exe,tmp):
    path=tmp/'fixation.json'
    # Mutate the actual serialized task, bypassing Python's range checks.
    body=path.read_bytes()
    cases=0
    for mode in ('run','interpret'):
        def bad(job):
            path.write_text(json.dumps(job))
            run=partial(subprocess.check_output,env=ENV,cwd=tmp,stderr=subprocess.PIPE,timeout=30)
            reject(run,[exe,mode,HERE/'fixation.nex'])
        for start,stop in [(-1,10),(1,8),(1.5,12),(7,16),(16,26),(23,32)]:
            job=json.loads(body)
            job[3:]=[start,stop,0]
            bad(job)
            cases+=1
        for slot,value in [(0,2),(1,-40),(2,16),(3,-16),(4,1.1),(5,2),
                           (10,-1),(11,2),(13,-1),(14,-.1),(20,0)]:
            job=json.loads(body)
            job[0][0][slot]=value
            bad(job)
            cases+=1
        job=json.loads(body)
        job[3:]=[0,8,0]
        job[0][4][4]=1
        bad(job)
        cases+=1
    return cases


def arguments():
    class Parser(argparse.ArgumentParser):
        def error(self,message):
            raise ValueError(message)
    parser=Parser(allow_abbrev=False)
    options(parser,parser.add_mutually_exclusive_group())
    def cue(*args):
        a=parser.parse_args(args)
        parse(parser,a)
        return a.mirada
    assert cue() is None
    assert cue('--mirada','escena')==dict(start=-1,stop=-1,reflection=100)
    assert cue('--mirada','camara@271-279','--reflejo','0')==dict(start=271,stop=279,reflection=0)
    for args in [('--reflejo','0'),('--mirada','camara@0-7'),('--mirada','camara@271-280'),
                 ('--mirada','camara@5-4'),('--mirada','camara@-1-9'),
                 ('--mirada','escena','--reflejo','101'),('--mirada','escena','--reflejo','-1')]:
        try:
            cue(*args)
        except ValueError:
            continue
        raise AssertionError(args)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    exe=parser.parse_args().nex.resolve(strict=True)
    arguments()
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        rows=scene()
        cases=[(0.,[0.,0.],0,-1,-1),(.19,[0.,0.],0,0,15),
               (-.14,[.04,-.08],1,17,25),(.11,[-.08,.09],0,2,13)]
        values=[check(exe,tmp,rows,*case) for case in cases]
        rejected=invalid(exe,tmp)
        axis,center=np.max(values,axis=0)
        print(json.dumps(dict(rays=2*len(rows)*len(cases),axis_error=float(axis),
                              principal_error=float(center),rejected=rejected)))
