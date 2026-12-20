"""Independent wall anchors, rejected plates and a 20 Hz clock oracle."""
import argparse
from datetime import datetime,timedelta
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from acting_movie import ROOT
from dial import instant,locate,projection,schedule


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError(args)


def plate(*circles,marked=True):
    # Synthetic dark dial on pale stone. Never use detector internals to
    # manufacture a passing image or assume a fixed location on set.
    wall=np.full((512,512),192,np.uint8)
    for x,y,r in circles:
        cv2.circle(wall,(x,y),r,26,-1,cv2.LINE_AA)
        if marked:
            for a in np.arange(12)*np.pi/6:
                u,v=np.cos(a),np.sin(a)
                def point(scale):
                    return round(x+r*scale*u),round(y+r*scale*v)
                cv2.line(wall,point(.54),point(.76),224,round(.064*r),cv2.LINE_AA)
    return wall


def verify(exe):
    for name,expected in [('midnight',0),('medianoche',0),('noon',43200),('mediodía',43200)]:
        assert instant('auto',name.upper())==expected
    assert instant('10:10','')==instant('1010','')==36600
    assert instant('235956','')==instant('23:59:56','')==86396
    for bad in ('','23','2400','22:60','13:59:60','12:1212','１２３４','3:02',' 1300','12.32','25:00'):
        reject(instant,bad,'midnight')
    for bad in ('beforemidnight','noonday','afternoon','midnight at noon'):
        reject(instant,'auto',bad)
    camera=dict(span=640,left=32,top=32)
    assert projection(camera,[200,200,100])==[282,218,125]
    for bad in ([70,70,71],[225,225,0],[400,420,70],[0,0],[128,100,70.2]):
        reject(projection,camera,bad)
    for opt in (['--esfera','90,90,40'],['--esfera','90,xxx','-r','1200']):
        p=subprocess.run([ROOT/'plano','.',*opt,'--nex',exe],capture_output=True)
        assert p.returncode==2 and b'--esfera' in p.stderr
    centers=[(122,120,87),(355,322,116)]
    anchors=[]
    for expected in centers:
        got=locate(plate(expected))
        assert max(abs(np.subtract(expected,got)))<=3,(expected,got)
        anchors.append(got)
    for bad in (plate(),plate(*centers),plate(*centers,marked=False),plate((39,40,106))):
        reject(locate,bad)
    rows=0
    for start,n,size in ((86396,160,128),(43198,280,0),(36632,160,0),(0,280,0)):
        native=None
        for mode in ('run','interpret'):
            motion,face=schedule(exe,start,n,True,size,mode)
            if size:
                if mode=='run':
                    native=face
                    assert np.ptp(face)>140
                else:
                    assert np.array_equal(native,face)
            for k,row in enumerate(motion):
                t=datetime(2001,1,1)+timedelta(seconds=start,milliseconds=50*k)
                sec=t.second+t.microsecond/1e6
                minute=t.minute+sec/60
                hour=t.hour%12+minute/60
                angles=np.deg2rad([30*hour,6*minute,6*sec])
                expected=np.stack([np.sin(angles),-np.cos(angles)],axis=1)
                assert np.max(np.abs(row[2:].reshape(3,2)-expected))<1e-10
                rows+=1
    print(json.dumps(dict(samples=rows,directions=3*rows,anchors=anchors,identical_face=True)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe',type=Path)
    verify(parser.parse_args().exe.resolve(strict=True))
