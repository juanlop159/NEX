"""Head-relative relief and travelling light for generated portraits.

Coordinates are in pixels in the neutral camera. A height field cannot
recover hidden surfaces. Reject folded scan lines instead of filling holes.
"""
import os
import subprocess

import numpy as np

from articulation import interpolate
from attention import coordinates
from parallax import smooth
from render import HERE, vector
from worker import require


def lighting(nex,rows,fps,side,gain):
    args = [len(rows),fps,side,gain,*rows[:,7]]
    buf = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'nocturne.nex'),
                                   *map(str,args)],env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    signals = np.stack([vector(line,5) for line in buf.splitlines()])
    require(signals.shape==(len(rows),5) and np.isfinite(signals).all()
            and np.array_equal(signals[0],signals[-1]),'lighting timeline')
    return signals


def unit(x):
    return x / np.sqrt(np.sum(x*x,axis=-1,keepdims=True))


class Head:
    """Orthographic depth in units of the observed interocular distance."""
    def __init__(self,rig):
        self.rig = rig
        a,b = rig['eyes']
        d = b[0]-a[0]
        nx,ny = rig['nose']
        mx,my = rig['mouth'][:2]
        ex,ey = (a[0]+b[0])/2,(a[1]+b[1])/2
        self.pivot = ex+.68*(ex-nx)
        self.y,self.x = np.indices((256,256),dtype='f')*2+1
        x,y = self.x,self.y

        def pad(u,v,w,h):
            return np.exp(-.5*(((x-u)/(d*w))**2+((y-v)/(d*h))**2))

        q = ((x-self.pivot)/(1.58*d))**2+((y-ey-.23*d)/(2.19*d))**2
        shell = np.exp(-.70*q-.13*q*q)
        depth = 1.12*shell
        depth += .215*pad(nx,ny,.197,.185)+.102*pad(.6*nx+.4*ex,ny-.30*d,.145,.285)
        depth += .104*pad(mx,my,.39,.24)+.093*pad(mx,my+.45*d,.35,.22)
        for cx,cy,*_ in rig['eyes']:
            depth += .083*pad(cx,cy+.50*d,.32,.25)-.068*pad(cx,cy,.31,.18)
            depth += .058*pad(cx,cy-.28*d,.34,.16)
        # A finite crop has no surface samples on the far side of an edge.
        fade = smooth(np.minimum(x-1,511-x)/min(110.,1.12*d))
        # In a macro crop the camera follows part of the turn. Keep the
        # taper beyond the eyes, otherwise the near eye stretches at the edge.
        follow = .56*smooth((d-118)/80.)
        fade *= smooth((1.66-q)/1.04)
        self.depth = (depth-follow)*d*fade
        self.weight = shell*fade
        self.face = smooth((1.16-q)/.76)
        dy,dx = np.gradient(depth*d,2.)
        self.normal = unit(np.stack([-dx,-dy,np.ones_like(dx)],axis=-1))

    def project(self,yaw):
        theta = np.deg2rad(float(yaw))
        c,s = float(np.cos(theta)),float(np.sin(theta))
        screen = self.x+(c-1)*(self.x-self.pivot)*self.weight+s*self.depth
        step = float(np.diff(screen,axis=1).min()*.5)
        require(step>.12,'folded head projection or unsupported crop')
        src = np.stack([np.interp(self.x[0],p,self.x[0]) for p in screen]).astype('f')
        nx,ny,nz = np.moveaxis(self.normal,-1,0)
        normal = np.stack([nx*c+nz*s,ny,nz*c-nx*s],axis=-1)
        uv = np.stack([src,self.y],axis=-1)
        return uv,normal,step

    def features(self,uv,row,field,lids):
        x,y = np.moveaxis(uv,-1,0)
        X,Y,u,v,alpha = coordinates(x,y,self.rig,row)
        live = interpolate(field,(X-1)*.5,(Y-1)*.5)
        if row[8]:
            keep = alpha>0
            shut = interpolate(lids,(u[keep]-1)*.5,(v[keep]-1)*.5)
            live[keep] += alpha[keep,None]*(shut-live[keep])
        return live


def full(field):
    # Pixel-centred linear upsampling without a decoder backend dependency.
    def expand(v):
        w = np.empty((len(v)*2,*v.shape[1:]),dtype='f')
        w[0],w[-1] = v[0],v[-1]
        w[1:-1:2] = .75*v[:-1]+.25*v[1:]
        w[2:-1:2] = .25*v[:-1]+.75*v[1:]
        return w
    return expand(expand(field).swapaxes(0,1)).swapaxes(0,1)


def sources(signal):
    u,v,beam,_,_ = signal
    key = unit(np.array([u,v,.87],dtype='f'))
    fill = unit(np.array([-1.63,-.66,.54],dtype='f'))
    return key,fill,float(beam)


def light_frame(rgb,head,uv,normal,signal):
    """Approximate diffuse and specular responses in linear light."""
    key,fill,beam = sources(signal)
    warm = np.array([1.,.57,.29],dtype='f')
    cool = np.array([.19,.61,1.],dtype='f')
    view = np.array([0.,0.,1.],dtype='f')
    face = head.face[...,None]
    def cosine(direction):
        return np.maximum(0,(normal@direction)[...,None])
    def shine(direction):
        return cosine(unit(direction+view))**38
    k = cosine(key)
    f = cosine(fill)
    diffuse = (.048+.054*face)*cool
    diffuse += (.53+.56*beam)*warm*k*(.18+.82*face)
    diffuse += cool*(.52*f+.25*f**4)*(.30+.70*face)
    specular = (.028*(1+beam)*warm*shine(key)+.024*cool*shine(fill))*face
    surface = np.concatenate([diffuse,specular,face],axis=-1)
    live = full(interpolate(surface,(uv[...,0]-1)*.5,(uv[...,1]-1)*.5))
    albedo = np.clip(rgb,0,1)**2.2
    linear = albedo*live[...,:3]+live[...,3:6]*np.minimum(1.,albedo*9)
    # Keep emissive lights away from the face. No fixed lamp coordinates.
    outside = (1-live[...,6:])**3
    # Preserve highlights on the neck without treating it as a lamp.
    cx,cy,r,_ = head.rig['mouth']
    y,x = np.indices((512,512),dtype='f')
    neck = smooth((y-cy)/max(1,1.6*r))*smooth((3.2-abs(x-cx-.65*r)/r)/1.05)
    outside *= (1-neck[...,None])
    linear += albedo*neck[...,None]*(1-live[...,6:])*np.array([.126,.068,.028],dtype='f')
    # A minimum footprint avoids treating isolated bright hair fibres as
    # streetlights. Use mean radiance, so a white hot core stays luminous.
    lum = albedo @ np.array([.25,.65,.10],dtype='f')
    for axis in (0,1):
        v = lum.swapaxes(0,axis)
        sums = np.pad(v,((7,7),(0,0)),mode='edge').cumsum(axis=0,dtype='d')
        lum = ((sums[14:]-sums[:-14])/14).astype('f').swapaxes(0,axis)
    red = smooth((albedo[...,0]-.53)/.37)*smooth((albedo[...,0]-albedo[...,1]-.27)/.35)
    red *= smooth((albedo[...,2]-albedo[...,1]+.02)/.08)
    emission = np.maximum(smooth((lum-.37)/.35),.45*red)[...,None]*outside
    linear += (albedo-linear)*emission
    return linear


def corneas(linear,uv,rig,style,shift,row,signal):
    """Resolve the live iris, pupil and two finite reflections inside the lids."""
    if row[8]>=.86:
        return []
    key,fill,beam = sources(signal)
    pupil = float(signal[3])
    lookup = full(uv)
    stats = []
    for (x,y,r,h,roll),eye in zip(rig['eyes'],style['eyes']):
        yy,xx = np.nonzero((abs(lookup[...,0]-x)<1.3*r)&(abs(lookup[...,1]-y)<1.2*r))
        X,Y = lookup[yy,xx].T
        c,s = float(np.cos(roll)),float(np.sin(roll))
        u,v = (X-x)*c+(Y-y)*s,(Y-y)*c-(X-x)*s
        opening = h*np.maximum(0,1-(u/r)**2)
        top = -opening*(1-.21*row[5]-1.85*row[8])
        bottom = opening*(1-.47*row[5]-.08*row[6])
        visible = smooth((v-top)/1.6)*smooth((bottom-v)/1.6)*(1-smooth(row[8]/.86))
        ix,iy = np.array(eye[:2])+shift
        radius = eye[2]
        az,el = np.deg2rad(row[:2])
        du,dv = 1.14*r*np.sin([az,el])
        dx,dy = c*du-s*dv,s*du+c*dv
        ax = (X-ix-dx)/(radius*np.cos(az))
        ay = (Y-iy-dy)/(radius*np.cos(el))
        rho = np.hypot(ax,ay)
        angle = np.arctan2(ay,ax)
        iris = visible*smooth((1.09-rho)/.19)
        ring = 1-.61*np.exp(-((rho-.93)/.108)**2)
        fibre = np.sin(31*angle+2.2*rho)*np.sin(17*angle-5*rho)
        lit = smooth(.46+.61*ay-.18*key[0]*ax)
        tone = (.023+.118*lit+.036*fibre)*ring*(.72+.8*beam)
        pigment = tone[:,None]*np.array(style['pigment'][:3],dtype='f')**2.2
        patch = linear[yy,xx]
        patch *= (1-.54*iris*smooth((np.min(patch,axis=-1)-.055)/.18))[:,None]
        patch += (style['pigment'][3]*iris)[:,None]*(pigment-patch)
        patch += (.95*iris*smooth((pupil+.085-rho)/.17))[:,None]*(.0018-patch)
        strengths = []
        for j,direction in enumerate((key,fill)):
            half = unit(direction+np.array([0,0,1],dtype='f'))
            gx,gy = half[:2]*radius*1.43
            # The centre of corneal curvature travels less than the iris.
            a = (X-ix-.36*dx-gx)/max(.61,.072*radius)
            b = (Y-iy-.36*dy-gy)/max(.56,.059*radius)
            if j==0:
                shape = np.exp(-.65*(a*a+b*b))+.065*np.exp(-.108*(a*a+b*b))
                color = np.array([1.,.78,.50],dtype='f')*(.56+.42*beam)
            else:
                shape = np.exp(-1.75*a*a-.18*b*b)
                color = np.array([.08,.18,.29],dtype='f')
            reflection = visible*shape
            patch += reflection[:,None]*color
            strengths.append(float(reflection.sum()))
        linear[yy,xx] = patch
        stats.append(strengths)
    return stats
