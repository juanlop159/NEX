"""Depth and exposure controls for the Axis geometry. Model assets remain unchanged."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'axis'))
import direct as axis
from volume import ENV,Body,Actor,Performer,vector,require,smooth,orbit,m,digest,content
from nocturne import full


def control(nex,rows,speed=1.,density=.55,engine='run'):
    require(rows.shape==(280,50) and np.isfinite(rows).all(),'invalid tracking rows')
    require(type(speed) in (float,int) and .6<=speed<=1.6 and
            type(density) in (float,int) and 0<=density<=1,'lamp speed or density')
    require(engine in ('run','interpret'),'unknown engine')
    request=dict(frames=rows[:,[1,27,28,18,20]].tolist(),speed=speed,density=density)
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'lamps.json').write_text(orbit.packed(request))
        data=subprocess.check_output([nex.resolve(),engine,HERE/'sweep.nex'],cwd=td,env=ENV,timeout=60)
    cols=np.stack([vector(line,10) for line in data.splitlines()])
    require(cols.shape==(280,10) and np.isfinite(cols).all()
            and np.max(abs(cols[:,0]))<=1.55 and np.max(abs(cols[:,5:]))<=1.02
            and np.min(cols[:,2:5])>=0 and np.max(cols[:,2:5])<=1,'invalid lamp output')
    stage=np.hstack((rows,cols[:,5:]))
    stage[:,16:21]=cols[:,:5]
    return stage


def track(rows,cue):
    # Pan the bed with the light. Trigger an overtone as each narrow
    # beam passes. The transient at the first pass follows its own clock.
    notes=cue['notes'].copy()
    power=rows[:,51]
    events=np.flatnonzero((power[1:-1]>power[:-2])&(power[1:-1]>=power[2:]))+1
    strikes=[int(t) for t in events if 30<=t<250]
    require(len(strikes)>0,'no beam within the shot')
    for i,t in enumerate(strikes):
        notes.append([t,57+7*(i%2),23,.095,float(rows[t,54]),2])
    return dict(cue,notes=notes,power=rows[:,18].tolist(),pan=rows[:,54].tolist(),accent=strikes[0])


class Depth:
    """Retain the winning camera depth only for the current frame."""
    def __init__(self,raster):
        self.raster=raster
        self.ends=raster.ends

    def draw(self,fields,shape):
        result=self.raster.draw(fields,shape)
        self.z=result[...,1].copy()
        self.ids=result[...,0].copy()
        return result

    def close(self):
        self.raster.close()


def shadow(z,occupied,scale,lamp):
    # Trace an orthographic ray toward the luminous window. Distances
    # and bias are in eye separations. A wider radius gives a soft edge
    # for remote occluders. Never extrapolate beyond the depth buffer.
    import cv2
    u,v=lamp
    require(scale>0 and np.isfinite(scale) and np.isfinite(lamp).all(),'light space')
    yy,xx=np.indices(z.shape,dtype='f')
    field=np.where(occupied,z,-8.).astype('f')
    visibility=np.zeros_like(field)
    for step in (.044,.075,.113,.165,.235,.326,.447,.59,.78,1.03):
        dx=np.float32(scale*step*u/.87)
        dy=np.float32(scale*step*v/.87)
        height=cv2.remap(field,xx+dx,yy+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,
                         borderValue=-8)
        blocked=smooth((height-field-step-.022)/(.02+.17*step))
        visibility=np.maximum(visibility,blocked)
    return cv2.GaussianBlur(visibility*occupied,(0,0),max(1.,scale*.032))*occupied


class Torso(Body):
    def __init__(self,nex,mesh):
        super().__init__(nex,mesh)
        self.raster=Depth(self.raster)

    def rays(self,x,y,yaw,endpoint):
        X,Y,A,B,hidden,normal,skin,phi,gain=super().rays(x,y,yaw,endpoint)
        row=self.row
        ids=self.raster.ids
        head=(ids>0)&(ids<=self.raster.ends[0])
        neck=(ids>self.raster.ends[0])&(ids<=self.raster.ends[1])
        z=self.raster.z
        scale=self.mesh.scale*row[21]*.5
        # Lamp coordinates are expressed before the final camera roll.
        c,s=np.cos(np.deg2rad(row[24])),np.sin(np.deg2rad(row[24]))
        u,v=row[16:18]
        key=np.array([c*u-s*v,c*v+s*u])
        self.dark=shadow(z,head|neck,scale,key)
        self.skin=skin
        a,b=self.local(x,y)
        # Attenuate the swept silhouette shift at the brow. The external
        # hair moves with a lag, while sockets and mouth retain their UV.
        fringe=smooth((abs(a)-.75)/.34)*smooth((1.62-abs(a))/.38)
        fringe*=smooth((b+1.4)/.42)*smooth((self.lip+.5-b)/.63)*(1-skin)
        breeze=self.mesh.scale*row[53]*.019*fringe
        # Fit one smoothly varying root displacement per image column.
        # Continue it above the brow instead of pinching the hair where
        # the reconstructed skull ends. Stay outside the eye apertures.
        import cv2
        anchors=np.exp(-.5*((b+.25)/.108)**2)
        anchored=((X-x)*anchors).sum(0)/np.maximum(anchors.sum(0),1.e-5)
        anchored=cv2.GaussianBlur(anchored[None,:],(0,1),scale*.15)
        crown=smooth((-b-.115)/.48)*smooth((1.72-abs(a))/.29)
        roll=np.deg2rad(row[35])*(b+.25)*self.mesh.scale
        X=X+crown*(x+anchored+roll-X)-breeze
        self.fiber=np.maximum(self.fiber,crown)
        self.uv=np.stack((X-self.offset,Y),axis=2).astype('f')
        self.stats.update(shadow_mean=float(self.dark[head].mean()),
                          shadow_pixels=int((self.dark>.25).sum()))
        return X,Y,A,B,hidden,normal,skin,phi,gain


def wetline(rgb,uv,rig,row):
    """Cool bounce and a narrow wet margin on the exposed lower lid."""
    if row[11]>=.86:
        return 0
    field=full(uv)
    count=0
    for x,y,r,h,t in rig['eyes']:
        i,j=np.nonzero((abs(field[...,0]-x)<1.1*r)&(abs(field[...,1]-y)<1.5*h))
        X,Y=field[i,j].T
        u=((X-x)*np.cos(t)+(Y-y)*np.sin(t))/r
        v=(Y-y)*np.cos(t)-(X-x)*np.sin(t)
        aperture=h*np.maximum(0,1-u*u)
        bot=aperture*(1-.55*row[14])
        top=-aperture*(1-.21*row[14]-1.85*row[11])
        seen=smooth((v-top)/2.)*smooth((1-abs(u))/.36)*(1-smooth(row[11]/.86))
        line=np.exp(-.5*((v-bot+.6)/.57)**2)*np.exp(-2.5*(u+.40*row[16])**2)
        base=rgb[i,j]
        exposed=smooth((bot-v)/1.4)
        # Keep the darkest part of the pupil black. Mix in cool ambient
        # only over intermediate tones, dropping to zero on highlights.
        lum=base@np.array([.21,.72,.07],dtype='f')
        bounce=.016*exposed*smooth((lum-.003)/.058)*smooth((.33-lum)/.20)
        extra=seen*(bounce+(.009+.016*row[18])*line)
        rgb[i,j]=base+(1-base)*extra[:,None]*[.54,.74,1.]
        count+=int((extra>.002).sum())
    return count


class Player(Performer):
    def __init__(self,nex,mesh,fields,endpoint,repair,mask,prepare):
        model=Torso(nex,mesh)
        Actor.__init__(self,model,fields,endpoint,repair,mask,prepare)
        model.matte=self.matte

    def draw(self,row,mode,tail):
        require(row.shape==(55,),'missing light cues')
        body=self.mesh
        body.row=row
        def illuminate(live):
            base=tail(live)
            # Occlusion acts on the learned diffuse colour before the
            # existing corneal highlights. Leave a cool skylight in shade.
            ambient=np.array([.66,.78,.89],dtype='f')
            return base*(1-full(body.dark[...,None])*(1-ambient)*(.62+.38*row[18]))
        pixels,stats=super().draw(row,mode,illuminate)
        radiance=(pixels.astype('f')/255.)**2.2
        stats['wet_px']=wetline(radiance,body.uv,self.rig,row)
        # Single scattering approximation. Fade into the background
        # behind the performer. Use the shifted silhouette of the head.
        from relief import sample
        from projector import camera
        x,y=camera(row)
        matte=sample(self.matte,x,y)[...,0]
        depth=np.clip(1-np.maximum(body.skin,matte),0,1)
        gy,gx=np.ogrid[-1:1:198j,-1:1:352j]
        distance=gx-.29*gy-1.18*row[50]
        path=np.exp(-.5*(distance/(.25+.096*gy))**2)
        fog=full((depth**2*path*row[52]*(.024+.105*row[51]))[...,None])
        tint=np.array([.57,.73,1.],dtype='f')
        output=radiance+fog*(tint-radiance)
        return np.rint(255*np.clip(output,0,1)**(1/2.2)).astype('uint8'),stats
