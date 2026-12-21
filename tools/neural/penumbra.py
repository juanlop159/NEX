"""Per-eye registration in learned activation space. No external eye images."""
import math
import subprocess
import cv2
import numpy as np
from dupla import HERE, require, vector
from vigia_motion import ease


def locate(stage, surface):
    from faceta_detail import luma
    stage.lid_features=surface.expand(stage.keys[-1])
    closed=luma(surface.readout(stage.lid_features))
    v,u=np.mgrid[-8:33,-10:11].astype('f')
    profiles=[]
    for ex,ey,r,h,roll in stage.lids:
        c,s=math.cos(roll),math.sin(roll)
        x,y=u*(r/18),v*(h/8)
        px,py=ex-.5+c*x-s*y,ey-.5+s*x+c*y
        require(px.min()>=0 and py.min()>=0 and px.max()<=511 and py.max()<=511,
                'eyelid outside the image')
        patch=cv2.remap(closed,px,py,cv2.INTER_LINEAR)
        profiles.append(np.median(patch,axis=1))
    require(np.isfinite(profiles).all(),'invalid closed pose')
    (stage.tmp/'fold.u8').write_bytes(np.rint(np.array(profiles)*255).astype('uint8').tobytes())
    rows=subprocess.check_output([stage.cfg.nex,'run',HERE/'penumbra_fold.nex'],
                                 cwd=stage.tmp,timeout=30).splitlines()
    pairs=[vector(row,4).tolist() for row in rows]
    require(len(pairs)==2 and all(0<=o<=2.625 and 0<=v<=255 and 0<=d<=1.4 and 0<=q<=1
                                  for o,v,d,q in pairs),'invalid eyelid fit')
    stage.correct_lids=any(row[3]>0 for row in pairs)
    if not stage.correct_lids:
        stage.lid_features=None
    return pairs


def sweep(x,y,fits,amount,lines):
    # Coordinates in the local tangent plane of each eye. Transport the
    # learned lash margin and lid as a single surface. Let the lower lid
    # take over progressively, instead of blending two visible creases.
    from vigia_motion import cover_lids
    a,b,previous=cover_lids(x,y,fits,amount)
    active=np.zeros_like(x)
    gate=np.zeros_like(x)
    for (ex,ey,r,h,roll),(origin,_,lift,confidence) in zip(fits,lines):
        c,s=math.cos(roll),math.sin(roll)
        u,v=((x-ex)*c+(y-ey)*s)/r, ((y-ey)*c-(x-ex)*s)/h
        arch=np.clip(1-(u/1.57)**2,0,1)
        # Limit side motion at the canthi. Near the lashes the vertical
        # derivative stays close to one to keep high frequencies intact.
        margin=confidence*(origin-lift)+(1-confidence)*.95
        travel=(1-amount)*(margin+1.06)*arch
        reach=margin-travel
        offset=h*(lift+travel)*ease((v+1.48)/1.45)*ease((1.76-abs(u))/.66)
        # Slight vertical compression of the learned lash edge, bringing
        # additional contrast from the surrounding learned skin into view.
        offset+=h*.59*np.tanh((v-reach)*1.34)*arch*ease((v+1.4)/.65)
        aperture=ease((1.97-abs(u))/.53)*ease((v+1.37)/.66)*ease((3.25-v)/.92)
        edge=reach+1.8*ease((amount-.58)/.32)
        w=aperture*ease((edge-v+.46)/.73)*ease(amount/.28)
        # A supported natural closing line already within the lower lid
        # keeps the original rig. Do not override it with a generic curve.
        m=aperture>0
        active=np.where(m,confidence,active)
        gate=np.maximum(gate,w)
        a=np.where(m,a+confidence*(x-s*offset-a),a)
        b=np.where(m,b+confidence*(y+c*offset-b),b)
    return a,b,previous+active*(gate-previous)

def native(stage, surface, table):
    from vigia_motion import lookup
    from faceta_detail import sample
    # Only touch the visible orbital area. Apply the same pose transform
    # to all 64 post-ReLU channels immediately before the learned readout.
    cx,cy,d=stage.eye
    y,x=np.mgrid[max(0,int(cy-.6*d)):min(512,int(cy+.6*d)),
                 max(0,int(cx-1.5*d)):min(512,int(cx+1.5*d))]
    motion=lookup(stage.current,x.astype('f')+.5,y.astype('f')+.5)
    u=x.astype('f')+.5+motion[...,0]
    v=y.astype('f')+.5
    a,b,w=sweep(u,v,stage.lids,stage.blink,stage.fold)
    keep=np.zeros_like(w)
    for (ex,ey,r,h,roll),(origin,_,lift,q) in zip(stage.lids,stage.fold):
        c,s=math.cos(roll),math.sin(roll)
        across=((u-ex)*c+(v-ey)*s)/r
        depth=((b-ey)*c-(a-ex)*s)/h
        keep=np.maximum(keep,q*ease((1.4-abs(across))/.6)*ease((1.27-abs(depth-origin))/.65))
    alpha=w*np.clip(8*motion[...,2],0,1)*ease(stage.blink/.65)*keep
    if not alpha.any():
        return
    m=alpha>0
    i,j=x[m],y[m]
    # Sample across the lash edge with the vertical six-tap kernel.
    data=sample(stage.lid_features.transpose(1,0,2),b[m]-.5,a[m]-.5,table)
    old=surface[j,i]
    surface[j,i]=old+alpha[m,None]*(np.maximum(data,0)-old)
