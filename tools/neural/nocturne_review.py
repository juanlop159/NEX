"""Read rendered pictures and saved observations. Never sample a hidden feature map."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_review import observations
from worker import require


def rgb(file):
    with Image.open(file) as im:
        require(im.mode=='RGB' and im.size==(512,512),'expected RGB portrait')
        return np.asarray(im,dtype='f')


def frame(folder,tick):
    return rgb(folder/f'frame_{tick:03d}.png')


def facial(f):
    a,b,n = (np.array(f[name])*512 for name in ('leftEye','rightEye','nose'))
    left,right = a.mean(0),b.mean(0)
    axis = right-left
    mid = (left+right)/2
    scale = np.linalg.norm(axis)
    require(scale>24,'tiny eyes')
    return dict(offset_px=float((n.mean(0)-mid)@axis/scale),
                width_ratio=float(np.ptp(a[:,0])/np.ptp(b[:,0])))


def texture(image,face):
    """Align by detected canthi regions alone. High-pass removes gradual shading."""
    a,b = [np.mean(face[k],axis=0)*512 for k in ('leftEye','rightEye')]
    dx,dy = (b-a)/96
    y,x = np.mgrid[0:70,-65:66]
    u,v = (a+b)*.5
    X,Y = u+dx*x-dy*y,v+dy*x+dx*y
    require(X.min()>=0 and X.max()<511 and Y.min()>=0 and Y.max()<511,'cropped cheek')
    i,j = X.astype(int),Y.astype(int)
    gray = Image.fromarray(image.astype('uint8')).convert('L')
    raw = np.asarray(gray,dtype='f')-np.asarray(gray.filter(ImageFilter.GaussianBlur(1.8)),dtype='f')
    return ((raw[j,i]*(1-X+i)+raw[j,i+1]*(X-i))*(1-Y+j)
            +(raw[j+1,i]*(1-X+i)+raw[j+1,i+1]*(X-i))*(Y-j))


def match(reference,test):
    """Held-out cheek patches. Same residual translation search for every subject."""
    scores = []
    for x,y in ((22,26),(90,26),(99,45),(87,51)):
        crop = reference[y-9:y+9,x-9:x+9]
        variants = np.lib.stride_tricks.sliding_window_view(
            test[y-17:y+17,x-17:x+17],crop.shape)
        def normalize(p):
            v = p-p.mean(axis=(-2,-1),keepdims=True)
            return v/np.maximum(1e-6,np.linalg.norm(v,axis=(-2,-1),keepdims=True))
        cc = np.sum(normalize(crop)*normalize(variants),axis=(-2,-1))
        scores.append(float(cc.max()))
    return float(np.median(scores))


def regions(image):
    # Sol at rest, original street. Fixed before looking for extrema.
    gray = (image/255.)**2.2 @ np.array([.2126,.7152,.0722])
    rects = {'background':(0,70,75,300),'lamp':(458,12,491,38),
             'left':(154,214,181,237),'right':(264,221,299,253),
             'cloth':(23,468,100,500),'hair':(367,320,422,389)}
    result = {k:float(gray[y:v,x:u].mean()) for k,(x,y,u,v) in rects.items()}
    result['mean'] = float(gray.mean())
    result['black_fraction'] = float((gray<.002).mean())
    result['clipped_fraction'] = float((image.max(axis=2)>=255).mean())
    return result


def glints(lit,dry,face):
    # In screen space a red-channel excess isolates the warm source from the
    # vertical blue window. Keep missing highlights as missing observations.
    output = []
    for side in ('leftEye','rightEye'):
        points = np.asarray(face[side])*512
        cx,cy = points.mean(0)
        extent = np.ptp(points[:,0])*.41
        y,x = np.mgrid[round(cy-extent):round(cy+extent+1),round(cx-extent):round(cx+extent+1)]
        delta = (lit[y,x,0]-dry[y,x,0])
        w = np.maximum(0,delta-70.)**2
        output.append(None if w.sum()==0 else float((w*(x+.5-cx)).sum()/w.sum()))
    return output


def compare(root):
    root = Path(root)
    ticks = (0,40,91,120,179,210)
    ref = observations(root/'passage')
    template = texture(frame(root/'passage',0),ref[0])
    poses = {}
    for name in ('passage','stay','day','cedar'):
        obs = observations(root/name)
        values = {}
        for k in ticks:
            f = obs[k]
            if not f:
                values[str(k)] = None
                continue
            img = frame(root/name,k)
            values[str(k)] = dict(**facial(f),cheek_r=match(template,texture(img,f)))
        poses[name] = values
    lights = {key:regions(frame(root/key,0)) for key in
              ('legacy','before','matched','day','passage','flip')}
    # Match mean luminance in linear space, for the exposure-only control.
    factor = lights['matched']['mean']/lights['before']['mean']
    lights['uniform'] = regions(frame(root/'before',0)*factor**(1/2.2))
    views = {}
    for key,dry in [('passage','dry'),('macro','sparse')]:
        obs = observations(root/key)
        views[key] = {str(k):glints(frame(root/key,k),frame(root/dry,k),obs[k]) if obs[k] else None
                      for k in ticks}
    return dict(poses=poses,light=lights,glints=views)
