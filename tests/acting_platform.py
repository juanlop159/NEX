"""Verify two platform geometries, NEX engines, refusals and a moving key."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from acting_movie import ROOT
from platform_light import Platform,anchors,light,vanishing


def exercise(exe):
    failures=[]
    def reject(reason,fn,*args):
        try:
            fn(*args)
        except ValueError:
            failures.append(reason)
            return
        raise AssertionError('accepted '+reason)

    # Independent ceiling lines, not a crop of the neural background.
    board=np.zeros((512,512,3),np.uint8)
    for start in (46,466):
        cv2.line(board,(start,0),(256,250),(255,255,255),14)
    assert np.max(np.abs(np.array(vanishing(board))-[256,250]))<1
    reject('dark',vanishing,np.zeros_like(board))
    reject('floodlit',vanishing,255-np.zeros_like(board))
    reject('one strip',vanishing,np.minimum(board,(np.arange(512)<256)[None,:,None]*np.uint8(255)))
    reject('shape',vanishing,board[:380])
    rows=[]
    for n,side,mode in [(160,1,'platform, red signal, wet pavement'),(280,-1,'andén mojado, señal roja')]:
        t=np.linspace(-1,1,n)
        control=np.stack([1.31*t,t*0,1-t*t,.4+0*t,t*18],axis=1)
        motion,post=light(exe,control,8,'run')
        other,body=light(exe,control,8,'interpret')
        assert np.array_equal(motion,other) and np.array_equal(post,body)
        assert np.allclose(motion[:,1],np.sin(np.arctan2(control[:,0],.87)),rtol=0,atol=1e-12)
        assert np.max(post[:,:,0])==255 and (post[:,:,0]>190).sum()>100
        camera=dict(x=384 if side==1 else -32,left=0 if side==1 else 384,span=512,top=4)
        config=anchors(board,camera,mode,None,None)
        assert config['base']==[camera['left']+256-side*140,316] and config['side']==side
        for place in ('dark room','red signal, wet floor','wet platform','station, red signal'):
            reject(place,anchors,board,camera,place,None,None)
        for p,h in (([],[]),([1,2],None),([128,300,0],[256,245]),([128,300,8],[18,245]),
                    ([400,300,8],[256,245]),([128,400,8],[256,245])):
            reject('geometry',anchors,board,camera,mode,p,h)
        manual=anchors(board,camera,'another set',config['base']+[10],config['horizon'])
        assert manual==dict(config,anchor='manual')
        config['key']=[[float(config['horizon'][0]+79*x),float(k)] for _,x,k in motion]
        fixture=Platform(config,body)
        plate=np.full((504,896,3),.003,dtype='f')
        first=fixture.paint(plate,0)
        mid=fixture.paint(plate,n//2)
        assert np.all(plate==np.float32(.003)) and np.isfinite(mid).all()
        assert np.array_equal(first,fixture.paint(plate,n-1))
        assert np.array_equal(mid,Platform(config,body).paint(plate,n//2))
        protected=slice(384,None) if side==1 else slice(0,512)
        assert np.array_equal(plate[:,protected],mid[:,protected])
        assert np.array_equal(plate[:246],(mid-first+plate)[:246])
        assert np.max(mid-first)>.05
        # Check direction of travel by measuring emitted energy, not the
        # coordinates of the predicted peaks in the plan.
        offsets=[]
        for i in [n//3,2*n//3]:
            gain=fixture.paint(plate,i)[:,:,0]-first[:,:,0]
            offsets.append(float(gain.sum(0)@np.arange(896)/gain.sum()))
        assert offsets[1]>offsets[0]+50
        rows.append(dict(frames=n,base=config['base'],travel=offsets))
    for opts in (['--poste','12,25,6'],['--horizonte','200,200'],['-s','-r']):
        q=subprocess.run([ROOT/'plano','.',*opts,'--nex',exe],capture_output=True,timeout=30)
        assert q.returncode==2 and (b'--senal' in q.stderr or b'choose a signal' in q.stderr)
        failures.append(opts[0])
    return dict(takes=rows,rejected=len(failures))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    print(json.dumps(exercise(parser.parse_args().nex.resolve())))
