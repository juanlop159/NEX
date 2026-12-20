"""Numerical and exclusion controls for the NEX material pass."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from acting_movie import ROOT
from finish import arcs,enamel,strands


def run(exe):
    g=dict(top=.18,bottom=.58,seam=.39,rest=[[-.8,.31],[.85,.44]],open=[[-1,-.08],[.97,.01]])
    p=np.linspace(0,1,101)
    a=arcs(exe,g,p)
    b=arcs(exe,g,p,'interpret')
    assert np.max(abs(a-b))<1e-6
    shut=np.array([.39,.39,-.8,.31,.85,.44])
    smile=np.array([.18,.58,-1,-.08,.97,.01])
    assert np.max(abs(a[:,:6]-(shut+p[:,None]*(smile-shut))))<1e-6
    assert (a[:43,6]==0).all() and (np.diff(a[:,6])>=0).all() and abs(a[-1,6]-.33)<1e-6
    for bad in ([-.1],[1.1],[]):
        try:
            arcs(exe,g,bad)
        except subprocess.CalledProcessError:
            continue
        raise AssertionError('invalid clock accepted')
    pix=np.array([[100,6,12],[160,103,94],[57,46,36],[146,146,146],
                  [157,134,110],[157,134,110],[157,134,110],[157,134,110],[93,120,140]],'uint8')
    u=np.zeros(len(pix))
    u[4]=1.05
    v=np.full(len(pix),.32)
    v[5:7]=[.08,.66]
    assert np.array_equal(enamel(pix,u,v,a[0]),pix)
    result=enamel(pix,u,v,a[-1])
    assert np.array_equal(result[:7],pix[:7])
    assert ((np.ptp(result[7:],axis=1)>20)&(np.ptp(result[7:],axis=1)<40)).all()
    y=lambda x: ((x/255.)**2.2)@np.array([.2126,.7152,.0722])
    assert abs(y(result)-y(pix)).max()<.002
    rgb=np.full((20,20,3),18,'uint8')
    rgb[:,8:]=72
    rgb[4,9]=[86,70,20]
    opacity=np.ones((20,20),'f')
    opacity[:,10:]=0
    loss=np.zeros((20,20,2),'f')
    loss[:,:,1]=.25
    loss[6,:,1]=0
    base=np.zeros_like(rgb,'f')
    base[8]=.4
    before=rgb.copy()
    strands(rgb,opacity,loss,base)
    expected=np.zeros_like(rgb)
    expected[:,8:10]=5
    expected[4,9]=0
    expected[[6,8]]=0
    assert np.array_equal(before-rgb,expected)
    print(json.dumps(dict(samples=len(p),invalid=3,edge=int((expected[:,:,0]>0).sum()),protected=7)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    run(parser.parse_args().nex.resolve())
