"""Compare original, unmodified reference textures to two complete takes. Use stored Vision observations."""
from pathlib import Path
import argparse
import json
import numpy as np
from beacon_measure import read_targets,evaluate,obs,SHOT
from engine import m,digest
from PIL import Image


def skin(path):
    # Sample registered strips below each eye. Count local chroma outliers.
    # These are diagnostic signals. No prescribed skin colour, texture or age.
    faces=obs(path/'obs.jsonl')
    measurements=[]
    for k in SHOT:
        face=faces[k]
        if not face:
            continue
        with Image.open(path/f'frame_{k:03d}.png') as im:
            rgb=np.asarray(im,dtype='f')
        left,right=[np.mean(face[t],axis=0)*[704,396] for t in ('leftEye','rightEye')]
        d=np.linalg.norm(left-right)
        for eye in (left,right):
            x,y=np.rint(eye+[0,.27*d]).astype(int)
            r=max(3,int(.11*d))
            crop=rgb[y-r:y+r,x-r:x+r]
            assert crop.shape==(2*r,2*r,3)
            chroma=crop-crop.mean(axis=-1,keepdims=True)
            variation=np.abs(chroma[1:]-chroma[:-1])
            measurements.append([float(np.mean(variation)),float(np.mean(variation>12)),
                                 float(np.abs(np.diff(crop.mean(axis=2),axis=0)).mean())])
    return dict(patches=len(measurements),mean=np.mean(measurements,axis=0).tolist() if measurements else None)


def compare(root,old,new,first):
    refs=read_targets(root)
    if first=='nai':
        refs.pop('ines')
    a,b=[m.manifest(p/'result.json') for p in (old,new)]
    assert len(a['frames'])==len(b['frames'])==280
    assert a['identity']=={k:v for k,v in b['identity'].items() if k!='prism'}
    assert b['identity']['prism']['actor']==first
    pair=a['identity']['take']['job']['pair']
    assert pair[0]==first
    assert a['audio']['stems']==b['audio']['stems'] and len(a['audio']['stems'])==4
    counts=[0,0]
    for k,(x,y) in enumerate(zip(a['frames'],b['frames'])):
        assert x['tick']==y['tick']==k and x['role']==y['role']
        assert (x['sha256']==y['sha256'])==bool(x['role'])
        counts[x['role']]+=1
    data=dict(changed=counts[0],preserved=counts[1])
    for name,path,doc in [('control',old,a),('prism',new,b)]:
        for f in doc['frames']:
            assert digest(path/('frame_%03d.png'%f['tick']))==f['sha256']
        for k,sha in doc['audio']['stems'].items():
            assert digest(path/(k+'.wav'))==sha
        for k,sha in doc['exports'].items():
            assert digest(path/k)==sha
        assert set(doc['exports'])=={'film.avi','film.mp4'}
        assert sorted(obs(path/'obs.jsonl'))==list(range(280))
        data[name]=dict(png=evaluate(path,refs,pair),skin=skin(path))
        if (old/'decoded.jsonl').exists() and (new/'decoded.jsonl').exists():
            data[name]['mp4']=evaluate(path,refs,pair,True)
    return data


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for item in ['references','control','prism']:
        p.add_argument(item,type=Path)
    p.add_argument('actor',choices=['ines','luz','nai'])
    a=p.parse_args()
    print(json.dumps(compare(a.references,a.control,a.prism,a.actor),indent=2,allow_nan=False))
