"""Rasterize NEX head sections and retain the material point, normals and visibility."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'duet'))
from plate import m, w, digest, require, vector, content
from sets import plate, STATION, QUAY
from relief import sample
from articulation import interpolate
from parallax import smooth
from nocturne import unit

ARC=(np.arange(321)-160)*.015
COLS=np.linspace(-1,1,321)
LIMIT=np.pi/2


class Mesh:
    def __init__(self,nex,info):
        self.info=info
        self.rig=rig=info['fit']['rig']
        a,b=np.asarray(rig['eyes'])[:,:2]
        self.center=(a+b)/2
        self.center[0]+=info['offset']*8
        self.scale=np.linalg.norm(b-a)
        self.c,self.s=(b-a)/self.scale
        def place(point):
            return self.local(point[0]+8*info['offset'],point[1])
        nx,ny=place(rig['nose'])
        mx,my=place(rig['mouth'])
        args=[ny,my,nx,mx,1.16]
        raw=subprocess.check_output([str(nex.resolve()),'run',str(HERE/'shell.nex'),*map(str,args)],
              env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=45)
        grid=np.stack([vector(line,324) for line in raw.splitlines()])
        require(grid.shape==(193,324) and np.isfinite(grid).all(),'surface sections')
        self.width,self.gain,self.py=grid[:,:3].T
        self.z=grid[:,3:]
        self.x=self.width[:,None]*np.sin(ARC)
        # Cross products of the ring and meridian derivatives.
        xu,xv=np.gradient(self.x)
        zu,zv=np.gradient(self.z)
        self.norm=unit(np.stack([-zv/56,zv*xu-xv*zu,xv/56],axis=2))
        require(np.all(np.isfinite(self.norm)),'bad surface normals')

    def local(self,x,y):
        a,b=x-self.center[0],y-self.center[1]
        return (self.c*a+self.s*b)/self.scale,(self.c*b-self.s*a)/self.scale

    def screen(self,x,y):
        return (self.center[0]+self.scale*(self.c*x-self.s*y),
                self.center[1]+self.scale*(self.s*x+self.c*y))

    def rotate(self,yaw):
        require(np.isfinite(yaw) and abs(yaw)<=39,'pose out of range')
        a=np.deg2rad(yaw)*self.gain[:,None]
        c,s=np.cos(a),np.sin(a)
        return self.x*c+self.z*s,self.z*c-self.x*s,c,s

    def chart(self,yaw):
        x,z,c,s=self.rotate(yaw)
        # Trace each row starting at the near silhouette. Split at every
        # back-facing interval and keep the intersection nearest the camera.
        pixels=np.clip(self.width[:,None]*COLS,x.min(1)[:,None],x.max(1)[:,None])
        param=np.empty_like(pixels)
        depth=np.full_like(pixels,-np.inf)
        for j,row in enumerate(x):
            front=np.diff(row)>0
            boundaries=np.flatnonzero(np.diff(np.r_[False,front,False]))
            for i,e in boundaries.reshape(-1,2):
                section=slice(i,e+1)
                inside=(pixels[j]>=row[i])&(pixels[j]<=row[e])
                u=np.interp(pixels[j],row[section],ARC[section])
                q=np.interp(u,ARC,z[j])
                wins=inside&(q>depth[j])
                param[j,wins]=u[wins]
                depth[j,wins]=q[wins]
        require(np.isfinite(depth).all(),'open geometry')
        N=self.norm
        n=np.stack((N[...,0]*c+N[...,2]*s,N[...,1],N[...,2]*c-N[...,0]*s),axis=2)
        normal=interpolate(n.astype('f'),param/.015+160,np.indices(param.shape)[0])
        return np.concatenate([param[...,None],depth[...,None],normal],axis=2).astype('f')

    def rays(self,x,y,yaw,endpoint):
        u,v=self.local(x,y)
        j=np.clip(v*56+88,0,192)
        radius=np.interp(j,np.arange(193),self.width).astype('f')
        q=u/radius
        i=(q+1)*160
        chart=interpolate(self.chart(yaw),i,j)
        phi=chart[...,0]
        material=interpolate(self.z[...,None].astype('f'),phi/.015+160,j)[...,0]
        gain=np.interp(j,np.arange(193),self.gain).astype('f')
        active=(np.abs(q)<1)&(gain>0)
        a=np.deg2rad(float(endpoint))*gain
        # The frontal view has no texture on the back of the head.
        # A reflected prior is explicitly marked for diffusion repair.
        sx=radius*np.sin(phi)
        ex=sx*np.cos(a)+material*np.sin(a)
        hidden=active&(abs(phi)>LIMIT)&(abs(yaw)>0)
        blend=smooth((1-abs(q))/.066)*active
        sx=u+blend*(sx-u)
        ex=u+blend*(ex-u)
        X,Y=self.screen(sx,v)
        A,B=self.screen(ex,v)
        n=chart[...,2:]
        normal=np.stack((self.c*n[...,0]-self.s*n[...,1],self.s*n[...,0]+self.c*n[...,1],n[...,2]),axis=2)
        alpha=smooth((1.02-abs(q))/.18)*gain
        return X,Y,A,B,hidden,normal,alpha,phi,gain
