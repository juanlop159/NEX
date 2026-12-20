"""Independent neural background and a neutral, actor-relative edge matte."""
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from depth_keys import load_key
from nocturne import full
from nocturne_take import anchors
from parallax import smooth
from portrait_cast import anchor,manifest
from recast import fingerprint,sources
from render import WEIGHTS,digest
from worker import require
from contour import proposal
from fit import silhouette


def layered(estimate):
    return estimate is not None and estimate['applied']


def verified_target(links,rig,style,spec,estimate):
    if not layered(estimate):
        return anchors(links,rig,style)
    # A plate has no actor in its latent. Never pass it off as a
    # constrained scene. Keep the verified actor and blink tensors intact.
    scene=links.scene
    doc=manifest(scene/'scene.json')
    _,parent,job,backend=anchor(links.actor)
    require(doc['version']=='nex-scene/1' and doc['free'] is True
            and doc['actor']==parent and doc['actor_job']==job and doc['spec']==spec
            and doc['backend']==backend==doc['origin'] and doc['weights']==WEIGHTS
            and doc['source']==sources(backend) and doc['nex']==digest(links.nex)
            and doc['locked']==0 and doc['mask']==fingerprint(np.zeros((64,64,1),dtype='f'))
            and doc['unet']==spec['job']['steps']==20 and spec['shift']==[0,0],
            'independent scene lineage')
    load_key(scene,dict(file='scene.f32',sha256=doc['sha256']))
    return anchors(SimpleNamespace(nex=links.nex,actor=links.actor,scene=None,pose=links.pose),rig,style)


def soften(pixels,part):
    # Trim the texture detector footprint. A local linear fit follows
    # hair against light skin or sky instead of blurring across the edge.
    d=cv2.distanceTransform(part,cv2.DIST_L2,5)
    soft=smooth((d-1.5)/5.)
    guide=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY).astype('f')/255
    def mean(x):
        return cv2.blur(x,(9,9))
    g,p=mean(guide),mean(soft)
    slope=(mean(guide*soft)-g*p)/(mean(guide*guide)-g*g+.0012)
    alpha=np.clip(mean(slope)*guide+mean(p-slope*g),0,1)
    alpha[d>10]=1
    alpha[d==0]=0
    return alpha


class Backdrop:
    def __init__(self,assets,rig,estimate):
        actor=assets/'actor/subject.png'
        plate=assets/'scene/scene.png'
        with Image.open(actor,formats=['PNG']) as img:
            rgb=np.asarray(img)
        part=proposal(rgb,rig,silhouette(rig))
        require(part is not None and hashlib.sha256(part.tobytes()).hexdigest()==estimate['component'],'different foreground')
        self.alpha=soften(rgb,part)
        with Image.open(plate,formats=['PNG']) as img:
            require(img.size==(512,512) and img.mode=='RGB','invalid background')
            light=(np.asarray(img,dtype='f')/255)**2.2
        # Resolve the distant plate once, in linear light. Leave highlight
        # energy in the bokeh but keep the key light on the moving actor.
        light=cv2.GaussianBlur(light,(0,0),2.35)
        emission=smooth((light.mean(axis=2,keepdims=True)-.39)/.48)
        moon=light*np.array([.12,.19,.30],dtype='f')
        self.background=moon+emission*(light-moon)*.72

    def compose(self,linear,uv):
        lookup=full(uv)-.5
        a=cv2.remap(self.alpha,lookup,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        linear+=(self.background-linear)*(1-a[...,None])
        return a
