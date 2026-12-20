"""One actor silhouette in neutral coordinates, fixed throughout the take."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image

from depth_keys import load_key
from portrait_cast import manifest
from recast import matte
from render import digest,vector
from worker import require

PROGRAM=Path(__file__).with_suffix('.nex')


def proposal(rgb,rig,outline):
    # OpenCV proposes a component. Colour alone confuses dark curls and
    # shadowed skin. Local detail helps separate them from defocused scenery.
    cv2.setNumThreads(1)
    y,x=np.mgrid[:512,:512]
    a,b=rig['eyes']
    d=b[0]-a[0]
    u,v=(a[0]+b[0])*.5,(a[1]+b[1])*.5
    hint=np.zeros((512,512),np.uint8)
    cv2.fillPoly(hint,[np.rint(outline).astype(np.int32)],1)
    hint=cv2.dilate(hint,np.ones((84,84),np.uint8))+2
    hint[(y<82)&(np.abs(x-u)>1.94*d)]=0
    grey=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    high=cv2.absdiff(grey,cv2.GaussianBlur(grey,(0,0),1.6)).astype('f')
    focus=cv2.blur(high,(7,7))
    # Avoid inferring a silhouette from a flat card.
    if np.mean(focus>4.2)<.005:
        return None
    core=((x-u)/(.82*d))**2+((y-v)/d)**2<1
    core|=((abs(x-u)<.38*d)&(y>=v))|(focus>4.2)
    hint[core]=1
    hint[(np.abs(x-u)>1.75*d)&(focus<.8)&~core]=0
    if min(np.count_nonzero(hint%2==c) for c in (0,1))<512:
        return None
    features=rgb.copy()
    features[:,:,2]=np.minimum(245,focus*12).astype('uint8')
    cv2.setRNGSeed(102)
    cv2.grabCut(features,hint,None,None,None,3,cv2.GC_INIT_WITH_MASK)
    _,labels=cv2.connectedComponents(hint%2)
    main=labels[int(v),int(u)]
    if not main:
        return None
    return cv2.morphologyEx((labels==main).astype('uint8'),cv2.MORPH_OPEN,
                            np.ones((5,5),np.uint8))


def profiles(component):
    # Median extent across each eight-pixel strip, including a top and
    # bottom knot. Keep the transition band inside the measured edge so
    # the old studio has room to be replaced by the diffusion step.
    lo=component.argmax(axis=1)
    hi=512-component[:,::-1].argmax(axis=1)
    valid=component.any(axis=1)&(hi-lo>=48)
    rows=[]; sides=[[],[]]
    for y in range(0,513,8):
        use=np.flatnonzero(valid[max(0,y-4):y+4])+max(0,y-4)
        if len(use)<3:
            continue
        rows.append(y)
        for i,extent in enumerate((lo,512-hi)):
            outer=int(np.median(extent[use]))
            inset=min(11,outer)
            sides[i].append(outer+inset if not i else 512-outer-inset)
    if len(rows)<36 or np.max(np.diff(rows))!=8:
        return None
    return rows,sides


def simplify(nex,sides,mode='run'):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'profile.json'
        path.write_text(json.dumps(sides,allow_nan=False))
        output=subprocess.check_output([nex,mode,PROGRAM],cwd=tmp,timeout=45,
            env=dict(os.environ,NEX_NO_UPDATE='1')).splitlines()
    require(len(output)==2,'expected two sides')
    result=[]
    for line in output:
        flags=vector(line,len(sides[0]))
        indices=np.flatnonzero(flags)
        require(np.isin(flags,[0,1]).all() and 2<=len(indices)<=24 and
                indices[0]==0 and indices[-1]==len(flags)-1,'invalid contour path')
        result.append(indices.tolist())
    return result


def changed(actor,pose):
    def read(folder,record,file):
        return load_key(folder,dict(file=file,sha256=manifest(folder/record)['sha256']))[0]
    return np.any(read(pose,'pose.json','closed.f32')!=read(actor,'actor.json','subject.f32'),axis=2)


def covered(mask,rig,delta):
    if np.any(delta & (mask!=1)):
        return False
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        for u in (x-r,x,x+r):
            if mask[int(y//8),int(u//8)]!=1:
                return False
    return True


def adapt(nex,actor,pose,rig,spec):
    image=actor/'subject.png'
    info=dict(version='nex-contour/1',program=digest(PROGRAM),host=digest(Path(__file__)),
              portrait=digest(image),opencv=cv2.__version__,applied=False,status='uncertain')
    with Image.open(image,formats=['PNG']) as photo:
        require(photo.mode=='RGB' and photo.size==(512,512),'invalid contour source')
        part=proposal(np.asarray(photo),rig,spec['outline'])
    if part is None:
        return spec,info
    info['component']=hashlib.sha256(part.tobytes()).hexdigest()
    data=profiles(part)
    if data is None:
        return spec,info
    rows,sides=data
    knots=simplify(nex,sides)
    paths=[[[side[k],rows[k]] for k in indices] for side,indices in zip(sides,knots,strict=True)]
    left,right=[np.interp(rows,*np.asarray(p).T[::-1]) for p in paths]
    if (right-left).min()<20:
        return spec,info
    outline=paths[0]+paths[1][::-1]
    candidate=dict(spec,outline=outline,band=16)
    info.update(vertices=len(outline),status='anchors')
    mask=matte(nex,candidate)[...,0]
    delta=changed(actor,pose)
    if not covered(mask,rig,delta):
        return spec,info
    info.update(applied=True,status='measured',locked=int((mask==1).sum()),
                pose_cells=int(delta.sum()),band=candidate['band'])
    return candidate,info
