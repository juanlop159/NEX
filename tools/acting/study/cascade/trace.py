"""Localize the dark lip mark of the Inés fixture. Diagnosis only."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'tests'))
from acting_movie import sha
from acting_platform_movie import metadata,verify,frame,decode
from gesture import displacement
from panorama import View,full


def probe(image,x,y):
    patch=image[y-4:y+4,x-6:x+7]
    assert patch.shape==(8,13)
    # Keep the upper lip and the lip seam distinct. Locate a dark point
    # within a five-pixel neighbourhood of the predicted source point.
    i,j=np.unravel_index(patch[2:7,4:9].argmin(),(5,5))
    cx,cy=int(x+j-2),int(y+i-2)
    return [cx,cy,int(image[cy,cx]),float(np.median(patch))]


def run(exe,night,take,wide):
    portrait=night/'assets/actor/subject.png'
    v=View(exe.resolve(),night,take,[0,0,0])
    d,_=metadata(wide)
    assert d['request']['film']==v.movie and d['camera']['x']==0 and v.n==160
    assert not v.contact and v.acting
    paths,_=verify(wide,d,160)
    source=cv2.imread(str(portrait),cv2.IMREAD_COLOR)
    original=probe(cv2.cvtColor(source,cv2.COLOR_BGR2GRAY),219,302)
    px,py=original[:2]
    assert (px,py)==(219,302)
    digest=hashlib.sha256()
    values=[]
    with decode(wide) as movie:
        for k in range(v.n):
            png,mp4,_=frame(paths[k],d['frames'][k],digest,movie)
            uv=v.model.project(v.turns[k],v.motion[k])[0]
            local=displacement(uv,v.optical,v.acting.offsets,v.acting.packets[k])
            plane=full(local)
            x=int(np.argmin(abs(plane[py,:,0]-(px+.5))))
            y=int(np.argmin(abs(plane[:,x,1]-(py+.5))))
            measures=[]
            for image in (png,mp4):
                gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
                measures.append([probe(gray,x+dx,y) for dx in (-15,0,15)])
            values.append(measures)
    assert digest.hexdigest()==d['export']['rgb']
    data=np.array(values)
    depth=data[:,:,:,3]-data[:,:,:,2]
    print(json.dumps(dict(portrait=sha(portrait),source=original,frames=v.n,movie=d['export']['mp4'],
           order=['png','h264'],columns=['x-15','mark','x+15'],fields=['x','y','gray','median'],
           median_drop=np.median(depth,axis=0).tolist(),
           lowest_drop=np.min(depth,axis=0).tolist(),
           deeper_than_both=np.sum(depth[:,:,1]>np.maximum(depth[:,:,0],depth[:,:,2]),axis=0).tolist(),
           samples={k:values[k] for k in (27,28,29,40,41,42,75,76,77)})))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','night','take','wide'):
        parser.add_argument(name,type=Path)
    if not __debug__:
        parser.error('enable assertions')
    args=parser.parse_args()
    run(**vars(args))
