"""Optional new background pass from an already rendered and verified casting take."""
import argparse
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from take import sources
from shoot import render, timeline
from stages import prepare, stage
from fit import NEURAL
from direction import content
from depth_keys import publish, rss
from nocturne_take import anchors
from portrait_cast import manifest
from recast import matte
from render import digest
from worker import require


def outline(path,rig,base,cap=False):
    """Use a color cut only for geometry. The neural sampler generates the background."""
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(178)
    raw = np.array(Image.open(path).convert('RGB'))
    left,right = rig['eyes']
    cx,cy = np.mean([left[:2],right[:2]],axis=0)
    d = right[0]-left[0]
    y,x = np.indices((512,512))
    corridor = np.zeros(x.shape,dtype='uint8')
    cv2.fillPoly(corridor, [np.rint(base).astype('int32')], 1)
    label = np.where(corridor,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype('uint8')
    label[((x-cx)/(.84*d))**2+((y-cy-.12*d)/(.98*d))**2<1] = cv2.GC_FGD
    label[(abs(x-cx)<.28*d)&(y>=cy)] = cv2.GC_FGD
    label[(abs(x-cx)>1.82*d)&(y<cy+.86*d)] = cv2.GC_BGD
    require((label==cv2.GC_BGD).sum()>=100,'insufficient side clearance')
    cv2.grabCut(raw,label,None,None,None,4,cv2.GC_INIT_WITH_MASK)
    _,cc = cv2.connectedComponents(label&1)
    inside = cc==cc[round(cy),round(cx)]
    # A single connected span per row excludes detached books, windows or rails.
    # Allow a little context to regenerate inside the hairline, well outside
    # the held facial features. Clip at the frame boundary.
    inset = .168*d
    sides = [[],[]]
    for v in np.linspace(0,512,24):
        strip = inside[max(0,int(v)-7):min(512,int(v)+8)]
        u = np.flatnonzero(strip.mean(0)>=.5)
        if len(u)<.46*d:
            continue
        # Follow the contiguous span through the head, excluding slivers
        # connected only at the top or bottom of the original backdrop.
        runs = np.split(u,np.where(np.diff(u)>4)[0]+1)
        central = min(runs,key=lambda arr: abs(arr-cx).min())
        if len(central)<.46*d:
            continue
        lo,hi = int(central[0]),int(central[-1])+1
        edges = (lo+inset if lo>0 else 0, hi-inset if hi<512 else 512)
        require(edges[1]-edges[0]>.23*d,'narrow cut')
        for arr,value in zip(sides,edges):
            arr.append([round(value,2),round(float(v),2)])
    require(len(sides[0])>=12,'small cut')
    # Include the entire elliptical inpaint support plus half the matte band
    # and a lattice cell. Clamp at the crop, then verify the actual mask.
    for i,(p,q) in enumerate(zip(*sides)):
        if i==0 and len(sides[0])>=2:
            p[0] = max(p[0], sides[0][1][0]-.24*d)
            q[0] = min(q[0], sides[1][1][0]+.24*d)
        for u,v,r,*_ in rig['eyes']+[rig['mouth']]:
            radius = 1.41*r if v!=rig['mouth'][1] else r
            if abs(p[1]-v) < 1.12*r+27:
                p[0] = round(max(0,min(p[0],u-radius-11)),2)
                q[0] = round(min(512,max(q[0],u+radius+11)),2)
    if cap:
        # A high contrast ceiling may be connected to hair at the top of
        # a cropped shot. Ask diffusion to complete that small edge again.
        for edge in sides:
            while len(edge)>12 and edge[0][1]<.28*d and edge[1][1]<cy-.98*d:
                edge.pop(0)
    return sides[0]+sides[1][::-1]


def execute(args):
    start = time.monotonic()
    old = manifest(args.input/'take.json')
    plan = old['plan']
    require(not plan['wardrobe'] and old['sources']==sources() and old['nex']==digest(args.nex)
            and __debug__ and not args.out.exists() and not args.out.is_symlink(), 'clean base take required')
    a = SimpleNamespace(**plan,text=plan['subject'],keep=True,log=[],nex=args.nex,assets=args.assets,
                        weights=args.weights,out=args.out,mp4=args.mp4,replay=True)
    a.preview = args.preview
    require(not a.preview or (not a.mp4 and min(a.preview)>=0 and max(a.preview)<160),'preview')
    production, target = prepare(a)
    require(target[4]==old['parent'] and production==manifest(args.input/'production.json'),'base changed')
    actor,pose = (a.assets/s['stage'] for s in a.log[-3:-1])
    spec = production['scene']
    rig = production['fit']['rig']
    spec['outline'] = outline(actor/'subject.png',rig,spec['outline'],args.cap)
    spec['band'] = 16
    if args.distant:
        spec['job']['prompt'] = ('soft out of focus distant lights, '+plan['place']+
                                 ', far away, night, blurred background, shallow depth, bokeh, f1.4 film')
        spec['job']['negative'] += ', foreground objects, sharp focus'
        spec['job']['seed'] += 67
    spec['job']['seed'] += 173*args.variant
    # A smaller orbital support is a fresh neural counterpose. Keep the
    # original receipt and require an exact match on all protected cells.
    for orbit, eye in zip(production['pose']['eyes'],rig['eyes']):
        orbit[2:] = [max(16,1.04*eye[2]),max(12,.74*eye[2])]
    mask = matte(a.nex,spec)
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        require(all(mask[int(y//8),int(u//8),0]==1 for u in (x-r,x,x+r)), 'cut crosses face')
    folder = a.assets/('place-'+content(spec)[:16])
    a.replay = args.replay
    pose = a.assets/('lids-'+content(production['pose'])[:16])
    stage(a,pose,NEURAL/'portrait_cast.py',production['pose'],actor)
    stage(a,folder,NEURAL/'recast.py',spec,actor)
    inputs = SimpleNamespace(nex=a.nex,actor=actor,pose=pose,scene=folder)
    from fit import garment
    production['wardrobe_after'] = garment(folder/'scene.png',rig,a.text)
    target = anchors(inputs,rig,production['fit']['style'])
    a.out.mkdir(parents=True)
    publish(a.out/'production.json',production)
    result = render(a,production,target,timeline(a))
    record = dict(result, version='nex-trim/1',base=digest(args.input/'take.json'),
                  source=digest(Path(__file__)),distant=args.distant,cap=args.cap,variant=args.variant,stages=a.log,seconds=time.monotonic()-start,
                  rss_bytes=rss(),unet=sum(s['unet'] for s in a.log if not s['cached']))
    publish(a.out/'trim.json',record)
    print('seconds',record['seconds'],'U-Net',record['unet'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','input','out','assets'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--variant',type=int,choices=(0,1,2),default=0)
    p.add_argument('--cap',action='store_true')
    p.add_argument('--distant',action='store_true')
    p.add_argument('--mp4',action='store_true')
    p.add_argument('--replay',action='store_true')
    p.add_argument('--preview',nargs='+',type=int)
    execute(p.parse_args())
