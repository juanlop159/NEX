"""Map a new 3D head pose into the film bank before the final decoder block."""
import math
import subprocess
from types import SimpleNamespace

import numpy as np

from attention import coordinates
from articulation import interpolate
from dupla import HERE, fingerprint, require, vector
from head_turn import displacement, project
from orilla_neck import extend, _bound
from vigia_bank import ANGLES


def jaw(nex, tmp, eye, mouth):
    rows = subprocess.check_output([nex,'run',HERE/'vigia_jaw.nex',*map(str,(*eye,*mouth))],
                                   cwd=tmp,timeout=60).splitlines()
    require(len(rows)==128,'unexpected jaw grid')
    return np.array([vector(row,384) for row in rows],dtype='f').reshape(128,128,3)


def hinge(flow, mesh, field, angle):
    # Rotate around the measured jaw axis. Preserve the occlusion mask even
    # when the moving underside overlaps the last visible skull ring.
    w,depth,lateral = field.transpose(2,0,1)
    theta = math.radians(angle)
    shift = (math.cos(theta)-1)*lateral-math.sin(theta)*depth
    dx = (1-w)*flow[...,0]+shift
    out = flow.copy()
    out[...,0] = -np.sign(theta)*_bound(_bound(abs(dx),1),0)
    out[...,1] = np.maximum(w,flow[...,1])
    out[...,2] = np.where(mesh[...,6]>0,out[...,1]*mesh[...,4],out[...,1])
    return out


def lookup(field, x, y):
    return interpolate(field,x*.25-.5,y*.25-.5)


def feature(field, x, y):
    return interpolate(field,(x-1)*.5,(y-1)*.5)


def eyelid_map(keys, rig):
    # Locate each change from open to shut in activation space. The detector
    # describes a box around the eye, not necessarily its optical center.
    y,x = np.indices((256,256),dtype='f')*2+1
    energy = np.mean(abs(keys[2]-keys[-1]),axis=2)
    fits = []
    for ex,ey,r,h,roll in rig['eyes']:
        c,s = np.cos(roll),np.sin(roll)
        u,v = ((x-ex)*c+(y-ey)*s)/r, ((y-ey)*c-(x-ex)*s)/h
        weight = energy**2*np.exp(-.45*u*u-.32*v*v)
        require(weight.sum()>0,'missing closed-eyelid signal')
        dx = float(np.clip((u*weight).sum()/weight.sum(),-.45,.45))*r
        dy = float(np.clip((v*weight).sum()/weight.sum(),-.5,.5))*h
        fits.append((float(ex+c*dx-s*dy),float(ey+s*dx+c*dy),r,h,roll))
    return fits


def ease(x):
    q = np.clip(x,0,1)
    return q*q*(3-2*q)


def cover_lids(x,y,fits,amount):
    # Carry the closed pose's lash line over the cornea. Open-eye pixels
    # are never sampled through the interior of a fully lowered lid.
    a,b = x.copy(),y.copy()
    gate = np.zeros_like(x)
    for ex,ey,r,h,roll in fits:
        c,s = np.cos(roll),np.sin(roll)
        u,v = ((x-ex)*c+(y-ey)*s)/r, ((y-ey)*c-(x-ex)*s)/h
        arch = np.clip(1-(u/1.57)**2,0,1)
        # The upper edge sits below the brow. Give the lower edge enough
        # reach to include the learned lash line on a fully closed eye.
        travel = h*1.38*(1-amount)*arch*ease((v+1.13)/1.18)
        aperture = ease((1.97-abs(u))/.53)*ease((v+1.37)/.66)*ease((3.25-v)/.92)
        edge = -.95*arch+1.92*amount + 2.*ease((amount-.57)/.36)
        w = aperture*ease((edge-v+.51)/.82)*ease(amount/.28)
        gate = np.maximum(gate,w)
        a = np.where(w>0,x-s*travel,a)
        b = np.where(w>0,y+c*travel,b)
    return a,b,gate


class Stage:
    def __init__(self, a, tmp, meta, rig, prepared):
        self.rig = rig
        self.eye = meta['eye']
        self.cfg = SimpleNamespace(nex=a.nex,width=512,height=512)
        self.tmp = tmp
        self.jaw = jaw(a.nex,tmp,self.eye,rig['mouth'])
        self.keys = prepared
        self.origin,_ = project(self.cfg,tmp,dict(start=[*self.eye,0],finish=[*self.eye,0]),0.)
        self.controls = {}
        for index, angle in enumerate(ANGLES):
            grid, proof, flow = self.mesh(angle)
            require(proof==meta['poses'][index]['projection'],'cached projection mismatch')
            self.controls[angle] = flow
        self.y,self.x = np.indices((256,256),dtype='f')*2+1
        self.control = a.control
        self.lids = eyelid_map(self.keys,rig)

    def mesh(self, degrees):
        head = dict(start=[*self.eye,0],finish=[*self.eye,float(degrees)])
        grid, proof = project(self.cfg,self.tmp,head,1.)
        return grid,proof,extend(displacement(self.origin,grid,head),grid,self.eye,degrees)

    def neighboring(self, low, x, y, ratio):
        # Invert the per-key backward field to register a visible feature
        # against its source. Solve only on the 4-pixel displacement lattice.
        accum = np.zeros_like(self.keys[0])
        total = np.zeros_like(x)
        for idx,coef in ((low,1-ratio),(low+1,ratio)):
            if coef<=0:
                continue
            flow = self.controls[ANGLES[idx]]
            u = x
            for _ in range(5):
                u = x-lookup(flow,u,y)[...,0]
            valid = lookup(flow,u,y)[...,2]
            weight = coef*np.clip(8*valid,0,1)
            accum += feature(self.keys[idx],u,y)*weight[...,None]
            total += weight
        return accum/np.maximum(total[...,None],1.e-6), np.clip(total,0,1)

    def frame(self, event):
        degrees, gaze, blink, brow, breath = map(float,event)
        grid, proof, flow = self.mesh(degrees)
        if not self.control:
            flow = hinge(flow,grid,self.jaw,degrees)
        self.current = flow
        # Preserve the original pose exactly at sub-quantum opacity.
        # Do not move the registration or the hidden field on the tail.
        self.blink = blink if blink*255 >= 1 else 0.
        movement = lookup(flow,self.x,self.y)
        x = self.x+movement[...,0]
        y = self.y
        # Transfer expression once in canonical coordinates, before the
        # visibility gate. The closed pose was sampled for the same identity.
        row = np.array([gaze,.39*breath,brow,0,0,.08*breath,0,0,0,0],dtype='f')
        u,v,lx,ly,mask = coordinates(x,y,self.rig,row)
        main = feature(self.keys[2],u,v)
        adjust=self.blink>0 and getattr(self,'correct_lids',False)
        default=cover_lids(x,y,self.lids,blink) if blink>0 else None
        slot = min(3,max(0,math.floor((degrees+12)/6)))
        t = (degrees-ANGLES[slot])/6
        joint,weight = self.neighboring(slot,u,v,t)
        # More independent information near the receding cheek. Keep the
        # learned lid closure and neutral background out of this mixture.
        hidden = (grid[...,6]>0)&(grid[...,4]==0)
        def pose(base,alpha,cover):
            if cover is not None:
                sx,sy,alpha=cover
                m=alpha>0
                lid=feature(self.keys[-1],sx[m],sy[m])
                base[m]+=alpha[m,None]*(lid-base[m])
            mix=.23*abs(degrees)/12*weight*(1-alpha)
            data=base+mix[...,None]*(joint-base)
            if hidden.any():
                patch=hidden.repeat(2,axis=0).repeat(2,axis=1)
                data[patch]=self.keys[slot][patch]*(1-t)+self.keys[slot+1][patch]*t
            return data
        # A blink must not move neighboring skin through the registration
        # estimator. Use its original guide on the five affected ticks.
        self.tracking=None
        if adjust:
            from penumbra import sweep
            self.tracking=pose(main.copy(),mask,default)
            default=sweep(x,y,self.lids,blink,self.fold)
        value=pose(main,mask,default)
        return value, dict(projection=proof,flow=fingerprint(flow),keys=[ANGLES[slot],ANGLES[slot+1]],
                           weight=t,hidden=int(hidden.sum()),features=fingerprint(value))
