"""Prove that the compact contact sheet covers every native RGB change."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes import HERE, Image, digest, m
from lumen_rgb import raw, receipt
from blink_sheet import boxes


def unit(nex):
    good=[[[4,7,18,52],[32,19,200,90]],[[640,339,704,395]],[[110,90,111,91]]]
    cases=[[],[[]],[[[1,3,0,4]]],[[[0,1,705,396]]],[[[-1,4,6,5]]],[[[5,2.1,60,250]]],
           [[[0,0,1,1]]*21],[[[0,0,1,1]]]*13]
    with tempfile.TemporaryDirectory() as t:
        for mode in ('run','interpret'):
            assert boxes(nex,Path(t),good,mode)==[(0,0,220,104),(620,325,704,396),(90,76,131,105)]
            for bad in cases:
                try:
                    boxes(nex,Path(t),bad,mode)
                except subprocess.CalledProcessError:
                    continue
                raise AssertionError((mode,bad))
    print(json.dumps(dict(engines=2,rejected=len(cases)*2)))


def audit(directory,base,new):
    doc=m.manifest(directory/'ojos.json')
    assert doc['version']=='nex-blink-sheet/1' and doc['columns']==['base','pestanas']
    assert doc['fields']==['focus','tick','x0','y0','x1','y1','left','row']
    assert doc['programs']=={name:digest(HERE/name) for name in ('blink_sheet.nex','blink_sheet.py')}
    path=directory/'ojos.png'
    assert digest(path)==doc['sha256']
    with Image.open(path) as image:
        assert image.mode=='RGB' and list(image.size)==doc['size']
        pixels=np.asarray(image)
    inputs=[receipt(folder) for folder in (base,new)]
    assert doc['stride']*2==pixels.shape[1]+4
    expected=[]
    total=0
    changed=0
    blank=np.full_like(pixels,21)
    expected_receipts=[]
    index=0
    next_row=0
    stride=doc['stride']
    widest=0
    for focus in (19,70,170):
        docs=[]
        for label in ('base','pestanas'):
            receipt_file=directory/str(focus)/label/'receipt.json'
            expected_receipts.append([str(focus),label,digest(receipt_file)])
            docs.append(m.manifest(receipt_file))
        assert docs[0]['inputs']==docs[1]['inputs']
        assert docs[0]['files']['mix.wav']==docs[1]['files']['mix.wav']
        if index:
            next_row+=4
        crop=None
        bounds=[]
        for k in range(focus-10,focus+10):
            total+=2*704*396
            frames=[raw(folder,doc0,k) for folder,doc0 in zip((base,new),inputs)]
            for rgb,proof in zip(frames,docs):
                assert hashlib.sha256(rgb.tobytes()).hexdigest()==proof['rgb'][str(k)]
            y,x=np.nonzero(np.any(frames[0]!=frames[1],axis=2))
            if not len(y):
                continue
            changed+=len(y)
            bounds.append((x.min(),y.min(),x.max()+1,y.max()+1))
            expected.append([focus,k])
            f,t,l,u,r,b,left,row=doc['rows'][index]
            assert [f,t]==[focus,k]
            index+=1
            assert 0<=l<=x.min()<=x.max()<r<=704 and 0<=u<=y.min()<=y.max()<b<=396
            if crop is None:
                crop=(l,u,r,b)
            assert crop==(l,u,r,b)
            for side,rgb in enumerate(frames):
                col=left+side*doc['stride']
                assert 0<=col and col+r-l<=pixels.shape[1] and 0<=row and row+b-u<=pixels.shape[0]
                blank[row:row+b-u,col:col+r-l]=rgb[u:b,l:r]
    assert expected_receipts==doc['receipts']
    assert expected==[r[:2] for r in doc['rows']] and len(expected)==15
    assert np.array_equal(blank,pixels)
    print(json.dumps(dict(rows=index,changed_pixels=changed,source_pixels=total,
                          sheet_pixels=pixels.size//3,width=pixels.shape[1],height=pixels.shape[0])))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--job',type=Path,nargs=3,metavar=('PAIRS','BASE_TURN','NEW_TURN'))
    a=parser.parse_args()
    if a.job:
        audit(*a.job)
    else:
        unit(a.nex.resolve())
