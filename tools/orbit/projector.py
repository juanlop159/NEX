"""Visibility-guided neural feature sampling for the Orbit camera."""
import numpy as np

from mesh import Mesh, require, interpolate, smooth, sample, unit, w
from pair import expression, light
from attention import sphere
from nocturne import full
from optics import lens
from expose import focus


def eyes(rig,style,row):
    # Remove the measured eccentricity of the original iris before rotating
    # each globe towards its own ray. Keep the eyelids attached to the skin.
    result=[]
    for j,((x,y,r,h,t),iris) in enumerate(zip(rig['eyes'],style['eyes'])):
        ray=row[5+3*j:8+3*j]
        u,v=iris[0]-x,iris[1]-y
        bias=(u*np.cos(t)+v*np.sin(t))/(r*1.14)
        azimuth=np.arctan2(ray[0],ray[2])-.76*np.arcsin(np.clip(bias,-.4,.4))
        elevation=np.arcsin(ray[1])
        result.append(np.rad2deg([azimuth,elevation]))
    return result


def rotate_eyes(X,Y,rig,angles):
    for (x,y,r,h,t),(az,el) in zip(rig['eyes'],angles):
        c,s=np.cos(t),np.sin(t)
        i=(abs(X-x)<1.24*r)&(abs(Y-y)<1.12*r)
        u,v=(X[i]-x)/r,(Y[i]-y)/r
        a,b=c*u+s*v,c*v-s*u
        aperture=h/r*np.maximum(0,1-(a/1.02)**2)
        inside=smooth((aperture+.044-abs(b))/(.36*h/r+.032))*smooth((1-abs(a))/.31)
        p,q=sphere(a,b,az,el,1.14)
        X[i]+=r*inside*((p-a)*c-(q-b)*s)
        Y[i]+=r*inside*((p-a)*s+(q-b)*c)


def camera(row):
    y,x=np.indices((198,352),dtype='f')*2+1
    x=(x-352)/float(row[21])
    y=(y-198)/float(row[21])
    c,s=np.cos(np.deg2rad(row[24])),np.sin(np.deg2rad(row[24]))
    a=384+c*x+s*y+row[22]
    b=240+c*y-s*x+row[23]
    require(0<a.min() and a.max()<768 and 0<b.min() and b.max()<512,'camera limits')
    return a.astype('f'),b.astype('f')


def shade(image,row,surface,normal,crease):
    wrap=unit(normal+np.array([0,0,.46],dtype='f'))
    env=full(light(wrap,surface,row[16:21],crease,False))
    albedo=np.clip(image,0,1)**2.2
    room=np.array([.24,.32,.49],dtype='f')
    vivid=smooth((albedo.max(axis=2)-.22)/.65)[...,None]
    response=env[...,:3]+(1-env[...,6:7])*(room+(.91-room)*vivid)
    glint=env[...,3:6]*np.minimum(1,albedo*8+.05)
    return focus(albedo*response+glint,env[...,7],4.1+.53*row[18])


class Actor:
    def __init__(self,mesh,fields,endpoint,repair,mask,prepare):
        self.mesh=mesh
        self.endpoint=endpoint
        self.stop=8*mesh.info['offset']
        self.rig=mesh.rig
        self.style=dict(mesh.info['fit']['style'],pigment=[.64,.51,.38,.42])
        self.main=prepare(fields[0])
        self.closed=prepare(fields[2])
        self.side=prepare(repair)
        self.mask=mask
        alpha=full(full(fields[1]))[...,0]
        import cv2
        cv2.setNumThreads(1)
        soft=cv2.GaussianBlur(alpha,(0,0),6.)
        self.matte=np.stack([soft,np.gradient(soft,axis=1)*.5],axis=-1)

    def draw(self,row,mode,tail):
        x,y=camera(row)
        yaw=0. if mode=='front' else row[1]
        require(0<=yaw/self.endpoint<=1,'uncalibrated side')
        X,Y,A,B,hidden,normal,skin,phi,gain=self.mesh.rays(x,y,yaw,self.endpoint)
        uv=np.stack((X-self.stop,Y),axis=2).astype('f')
        act=np.zeros(10,'f')
        act[2:]=[row[12],row[13],.93*row[13],row[14],row[14],yaw,row[11],row[15]]
        U,V,H,K,gate,crease=expression(uv[...,0],uv[...,1],self.rig,act)
        angles=eyes(self.rig,self.style,row)
        rotate_eyes(U,V,self.rig,angles)
        live=sample(self.main,U+self.stop,V)
        lid=gate>0
        if lid.any():
            values=sample(self.closed,H[lid]+self.stop,K[lid])
            live[lid]+=gate[lid,None]*(values-live[lid])
        # Register the endpoint at the same *surface* point. Only sample
        # its learned side within the support. Prefer it at grazing angles.
        mix=interpolate(self.mask,(A-4)/8,(B-4)/8)[...,0]
        travel=abs(yaw/self.endpoint)
        weight=smooth((mix-.12)/.78)*smooth(travel*1.19)
        grazing=smooth((abs(phi)-.76)/.74)
        weight=np.maximum(weight,smooth(mix*1.5)*grazing*smooth(travel*2.25))
        # Keep the high-frequency stubble in the centre of the chin. The
        # SD key is intended for the side wall, where there is no frontal UV.
        local_x,local_y=self.mesh.local(A,B)
        temple=smooth((-row[27]*local_x-.24)/.45)
        weight*=.12+.88*temple
        weight*=1-smooth(gate)
        if mode=='geometry':
            weight[:]=0.
        use=weight>0
        if use.any():
            values=sample(self.side,A[use],B[use])
            live[use]+=weight[use,None]*(values-live[use])
        coverage=sample(self.matte,x,y)
        # The far eye travels towards the contour. The neutral silhouette
        # alone would blur this eye into the background as the nose turns.
        moving=sample(self.matte,X,Y)[...,0]
        coverage[...,0]=np.maximum(coverage[...,0],moving*gain)
        coverage[...,0]=np.maximum(coverage[...,0],smooth(skin*1.35))
        coverage[...,1]*=1-skin
        surface=np.concatenate([skin[...,None],coverage],axis=-1).astype('f')
        rgb=shade(tail(live),row,surface,normal.astype('f'),crease)
        for j,(az,el) in enumerate(angles):
            act[:2]=az,el
            lens(rgb,uv,dict(eyes=[self.rig['eyes'][j]]),
                 dict(self.style,eyes=[self.style['eyes'][j]]),[0,0],act,[*row[16:20],yaw])
        gy,gx=np.ogrid[-1:1:396j,-1:1:704j]
        rgb*=1-.235*(gx**2+gy**2)[...,None]
        require(rgb.shape==(396,704,3) and np.isfinite(rgb).all(),'exposure')
        return w.rgb8(np.maximum(rgb,0)**(1/2.2)),dict(hidden=int(hidden.sum()),side=int(use.sum()),
            coverage=float(weight[hidden].mean()) if hidden.any() else 0.)
