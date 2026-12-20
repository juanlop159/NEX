"""Material of the visible cornea, in the selected actor's moving eye frames."""
import json
import subprocess

import numpy as np

from chart import HERE, full, require, smooth
from continuity import ENV, vector
from eyelid import Patch,expose_globe,local
from light import blur,gray
from night import lamps


DEPTH=.36
INDEX=1.34
SCALE=1.69

# The two shaders share the same 8-bit source. Preserve the original
# binary32 input and exponent, evaluate in binary64 and round just once
# into the table. SIMD-specific float32 power approximations can cross
# a final half-code boundary even on the same decoded RGB frame.
def _linear_table():
    values=np.arange(256,dtype=np.float32)/np.float32(255)
    table=np.power(values.astype(np.float64),float(np.float32(2.2))).astype(np.float32)
    table.flags.writeable=False
    return table


LINEAR_RGB=_linear_table()


def chief(nex,tmp,rig,rows,mode='run',angles=None):
    path=[]
    for row in rows:
        for i,eye in enumerate(rig['eyes']):
            path.append([*row[44+3*i:47+3*i],row[1],row[34],eye[4] if angles is None else angles[i]])
    (tmp/'chief.json').write_text(json.dumps([path,DEPTH,INDEX],allow_nan=False))
    lines=subprocess.check_output([nex.resolve(),mode,HERE/'chief.nex'],
                                 cwd=tmp,env=ENV,timeout=60).splitlines()
    return np.stack([vector(line,8) for line in lines]).reshape(len(rows),2,8)


def trace(nex,tmp,rays,controls,mode='run',depth=DEPTH,index=INDEX,stage=None,separate=False):
    require(not separate or stage is not None,'missing light schedule')
    spec=[]
    for i,(xy,ctrl) in enumerate(zip(rays,controls)):
        require(xy.ndim==2 and xy.shape[1]==2,'invalid ray grid')
        spec.append([*ctrl[:6],len(xy)])
        xy.astype('<f4').tofile(tmp/f'rays{i}')
    args=[*spec,depth,index]
    if stage is not None:
        lights,tilts=stage
        args.extend([lights.tolist(),list(tilts)])
        if separate:
            args.append(2)
    (tmp/'dome.json').write_text(json.dumps(args,allow_nan=False))
    subprocess.run([nex.resolve(),mode,HERE/'dome.nex'],check=True,cwd=tmp,env=ENV,timeout=30)
    data=[np.fromfile(tmp/f'hits{i}','<f4').reshape(len(xy),6) for i,xy in enumerate(rays)]
    require(all(np.isfinite(d).all() for d in data),'invalid lens result')
    if stage is not None:
        def read(prefix):
            light=[np.fromfile(tmp/f'{prefix}{i}','<f4').reshape(len(xy),3) for i,xy in enumerate(rays)]
            require(all(np.isfinite(d).all() and (d>=0).all() for d in light),'invalid reflection')
            return light
        key=read('light')
        return data,list(zip(key,read('fill'))) if separate else key
    return data


def fit(samples,eye,style,side):
    # Register three early observations by their target, never by a detected
    # pupil. Seek the shared dark-to-light limbus on both sides of that ray.
    r,h=eye[2:4]
    radius=style[2]
    trial=np.linspace(.76,1.24,25)
    sectors=[]
    pigments=[]
    for row,uv,pixels in samples:
        patch=Patch(uv,eye,pixels)
        x,y=row[44+3*side:46+3*side]*1.14*r
        def read(offset,vertical):
            q=(x+radius*offset)/r
            b=(y+radius*vertical)/h
            rgb,ok=patch.sample(q.ravel(),b.ravel())
            exposed=(abs(b)<.75*(1-q*q))&(ok.reshape(b.shape)>.99)
            return rgb.reshape(*b.shape,3),exposed
        arc=np.linspace(-.27,.27,11)
        a=np.stack([np.cos(arc),-np.cos(arc)])[:,None,:]
        b=np.sin(arc)[None,None,:]
        def ring(rho):
            return read(rho*a,rho*np.broadcast_to(b,a.shape))
        hi,valid=ring(trial[None,:,None]+.10)
        lo,covered=ring(trial[None,:,None]-.11)
        weight=(valid&covered).astype(float)
        response=np.clip(gray(hi-lo),-32,70)
        sectors.append((weight*response).sum(-1)/np.maximum(5,weight.sum(-1)))
        color,ok=ring(np.linspace(.56,.83,11)[None,:,None])
        pigments.append(color[ok])
    signal=np.median(sectors,0)
    cost=signal.mean(0)+.26*signal.min(0)-21*((trial-1)/.24)**2
    radius=radius*trial[np.argmax(cost)]
    swatch=np.concatenate(pigments)
    require(len(swatch)>12,'insufficient iris samples')
    color=np.median(swatch,0)
    # Preserve actor hue under changing exposure. Reject clipped highlights.
    tint=np.clip((color+13)/(gray(color)+13),.54,1.52)
    # Keep a bounded texture from the actor's own material. Reject the
    # original highlights, pupils and the lashes at the aperture boundary.
    row,uv,pixels=samples[0]
    tile=Patch(uv,eye,pixels)
    level=gray(tile.rgb)
    signal=(level-blur(level,2.4))/(gray(color)+24)
    tile.rgb=np.clip(signal,-.24,.24)*(1-smooth((level-gray(color)-18)/32))
    offset=row[44+3*side:46+3*side]*1.14*r
    return float(radius),tint.astype('f'),tile,offset


def footprint(q,b,pts,r,h):
    # Four pixel quadrants in the camera plane. Transport them with the
    # local screen-to-eye Jacobian, including shear on the receding side.
    i,j=pts
    def taps(v,unit):
        y,x=v.shape
        du=(v[i,np.minimum(j+1,x-1)]-v[i,np.maximum(j-1,0)])*.125
        dv=(v[np.minimum(i+1,y-1),j]-v[np.maximum(i-1,0),j])*.125
        # Do not integrate across a mesh seam into another surface.
        ok=np.maximum(abs(du),abs(dv))*unit<=1.
        return v[pts]+np.stack([-du-dv,du-dv,-du+dv,du+dv])*ok
    return taps(q,r).ravel(),taps(b,h).ravel()


def coordinates(field,eye,radius,ctrl,wet=False):
    r,h=eye[2:4]
    q,b=local(field,eye)
    pts=np.nonzero((abs(q)<1.05)&(b > -1.17)&(b < (1.92 if wet else 1.17)))
    q,b=footprint(q,b,pts,r,h)
    a=np.stack((q*r,b*h),1)
    center=ctrl[:2]*1.14*r
    rays=(a-center)/(SCALE*radius)+ctrl[6:8]
    return pts,q,b,rays


def illuminate(old,field,grid,hit,reflection,eye,row,lights,material,film=None,window=None,
               exposure=1.,shift=0.,*,rim=None):
    pts,q,b,_=grid
    x,y,nx,ny,nz,ci=hit.T
    valid=ci>0
    arch=np.maximum(0,1-q*q)
    top=-arch*(1-.21*row[14])
    lower=arch*(1-.55*row[14])
    if rim is not None:
        lower=lower+rim.edge(q)
    gate=smooth((b-top+.045)/.39)*smooth((lower-b+.045)/.34)*smooth((1-abs(q))/.36)
    shade=.18+.82*smooth((b-top)/1.47)
    # Normalize paraxial magnification once. One radius for pupil, stroma
    # and limbus. Glints see the front surface instead of the iris plane.
    px,py=np.stack([x,y])*SCALE/(1-DEPTH*(1-1/INDEX))
    rho=np.where(valid,np.hypot(px,py),2.)
    mask=smooth((1.14-rho)/.27)
    key,fill=lights
    skin=(b>lower+.1)&(abs(q)<.65)
    require(skin.any(),'missing exposure rim')
    old=np.tile(old,(4,1))
    value=gray(old)
    local_light=np.median(value[skin])
    visible=np.tile(1-.70*field[pts][:,6],4)
    energy=(.039+.26*min(.57,local_light)+.10*key[3]*visible+.055*fill[3])
    falloff=(1-.57*q*q)*shade
    sclera=energy*falloff*np.clip(.75+.25*value/np.maximum(energy*falloff,.015),.7,1.23)
    base=sclera[:,None]*[1.04,1.,.96]
    pupil=smooth((rho-row[19]+.135)/.25)
    limbus=smooth((1.02-rho)/.24)
    band=.32+.68*limbus
    scatter=(.76+.37*smooth(.5+.76*py-.43*px*key[0]))*(.64+.59*key[3]*visible)
    radius,tint,tile,offset=material
    q0,b0=(offset[0]+radius*px)/eye[2],(offset[1]+radius*py)/eye[3]
    detail,seen=tile.sample(q0,b0)
    fibres=1+detail*seen*smooth((.94-q0*q0-abs(b0))/.48)
    pigment=(.063*pupil*scatter*band*shade*fibres)[:,None]*tint**1.72
    pigment+=.0016
    if shift>0:
        # The socket darkens the nasal corner and the upper edge.
        # Carry the warm lid bounce into the revealed white, with the
        # actor's measured high frequencies in the head chart. A fresh
        # white must not inherit a dark circle at the previous gaze.
        texture,valid_tex=tile.sample(q,b)
        reflected=np.clip(film[2]/np.maximum(gray(film[2])[:,None],.04),.4,1.65)
        warmth=(.15+.32*q*q+.21*smooth((b+.05)/.86))*film[3]
        color=1+warmth[:,None]*(reflected-1)
        bend=np.sqrt(np.maximum(0,1-(q/1.14)**2-(b*eye[3]/(1.14*eye[2]))**2))
        shade2=(.58+.42*bend)*(.48+.52*shade)
        shade2*=.64+.36*smooth((lower-b)/.52)
        white=energy*falloff*shade2*(1+.36*texture*valid_tex)
        base+=shift*(white[:,None]*color-base)
        pigment*=1+shift*.19*pupil[:,None]
    rgb=base+(pigment-base)*mask[:,None]
    # Only rays reaching a finite source add light. The inherited
    # portrait already contains its ambient reflections.
    fresnel=.021+.979*(1-np.minimum(ci,1))**5
    specular=(.58+.42*shade)*valid*np.minimum(2.1,fresnel/.021)
    if window is None:
        coat=reflection*(visible*(.58+.42*shade)*valid*np.minimum(2.1,fresnel/.021))[:,None]
    else:
        key_light,fill_light=reflection
        second=np.tile(1-.70*window[pts],4)
        coat=(key_light*visible[:,None]+fill_light*second[:,None])*specular[:,None]
    # Preserve local contrast and the registered limbus. Reduce the
    # diffusion layer at grazing angles. Do not paint a second white spot
    # over an existing reflection. Integrate radiance before encoding.
    mix=gate*(.12+.34*mask)*(.35+.65*ci**2)
    gloss=gate*(1-smooth((value-.055)/.20))
    sample=old+(rgb-old)*mix[:,None]+coat*gloss[:,None]
    if film is not None:
        from tear import transmit
        args=(film,old,coat*exposure,rgb,hit,mask,q,b,eye,top,lower,gate,radius,shift)
        sample=transmit(*args) if rim is None else transmit(*args,lid=rim)
    return np.clip(sample.reshape(4,-1,3).mean(0),0,1)


def anchors(nex,tmp,rows,role,mode='run'):
    require(mode in ('run','interpret'),'invalid calibration engine')
    payload=[rows[:,[0,1,11]].tolist(),int(role)]
    (tmp/'front.json').write_text(json.dumps(payload,allow_nan=False))
    try:
        raw=subprocess.check_output([nex.resolve(),mode,HERE/'front.nex'],cwd=tmp,env=ENV,
                                    stderr=subprocess.PIPE,timeout=30)
    except subprocess.CalledProcessError as exc:
        raise ValueError('missing front apertures') from exc
    values=vector(raw.strip(),3)
    ticks=list(map(int,values))
    start,middle,end=ticks
    require(list(values)==ticks and 0<=start<middle<end<len(rows) and
            np.all(rows[start:end+1,0]==role) and
            all(abs(rows[k,1])<5 and rows[k,11]<=.04 for k in ticks),'invalid front apertures')
    return ticks


class Cornea:
    def __init__(self,nex,tmp,chart,rows,load,wet=False,cue=None):
        self.nex,self.tmp,self.chart,self.rows=nex,tmp,chart,rows
        self.wet=wet
        self.angles=[e[4] for e in chart.rig['eyes']]
        self.exposure=np.ones(len(rows))
        self.radii=None
        self.disks=None
        self.shifts=np.zeros((len(rows),2))
        if cue is None:
            self.light=lamps(nex,tmp,rows)
            self.controls=chief(nex,tmp,chart.rig,rows)
        else:
            from fixation import project
            from eyelid import disks
            require(wet,'directed gaze needs independent lamps')
            aimed,self.light,self.angles,weight,self.exposure=project(
                nex,tmp,rows,chart.rig,chart.role,cue,style=chart.style)
            if 'points' in cue:
                from fixation import accommodate
                self.radii=accommodate(nex,tmp,rows,aimed,self.angles,weight,cue)
            self.controls=chief(nex,tmp,chart.rig,aimed,angles=self.angles)
            self.disks=disks(nex,chart.rig,chart.style,aimed)
            for i,eye in enumerate(chart.rig['eyes']):
                cols=slice(44+3*i,46+3*i)
                travel=np.linalg.norm(aimed[:,cols]-rows[:,cols],axis=1)*1.14*eye[2]
                self.shifts[:,i]=smooth(travel/chart.style['eyes'][i][2])
        ticks=anchors(nex,tmp,rows,chart.role)
        samples=[(rows[k],full(chart.sample(rows[k])),load(k)) for k in ticks]
        eyes=zip(chart.rig['eyes'],chart.style['eyes'])
        self.fits=[fit(samples,e,a,i) for i,(e,a) in enumerate(eyes)]
        self.proof=dict(views=ticks,radii=[f[0] for f in self.fits],
                        tint=[f[1].tolist() for f in self.fits],index=INDEX,depth=DEPTH,scale=SCALE,
                        samples_per_pixel=4,emitters=2)
        if self.wet:
            self.proof['film']='nex-tear/2'
        if cue is not None:
            from chart import content
            self.proof['fixation']=dict(version='nex-fixation/1',cue=cue,
                axes=content(self.controls.tolist()),lights=content(self.light.tolist()),
                angles=self.angles,envelope=content(weight.tolist()))
            if self.radii is not None:
                self.proof['fixation']['pupil']=content(self.radii.tolist())
            if 'score' in cue:
                self.proof['fixation']['radiance']=content(self.exposure.tolist())

    def frame(self,k,rgb,disks):
        row=self.rows[k]
        require(row[0]==self.chart.role and row[11]<=.04,'expected an open aperture')
        field=full(self.chart.sample(row))
        eyes=self.chart.rig['eyes']
        controls=self.controls[k]
        grids=[coordinates(field,e,f[0],c,self.wet) for e,f,c in zip(eyes,self.fits,controls)]
        hits,lights=trace(self.nex,self.tmp,[g[-1] for g in grids],controls,
                          stage=(self.light[k],self.angles),separate=self.wet)
        if self.disks is not None:
            disks=self.disks[k]
        if self.radii is not None:
            row=row.copy()
            row[19]=self.radii[k]
        dst=expose_globe(rgb,field,self.chart.rig,disks,row,self.chart.style)
        films=[None,None]
        window=None
        if self.wet:
            from tear import prepare,window_shadow
            window=window_shadow(self.chart.body,row)
            films=prepare(self.nex,self.tmp,dst,field,grids,eyes,controls)
        for g,d,refl,e,fit,film,shift in zip(grids,hits,lights,eyes,self.fits,films,self.shifts[k]):
            old=LINEAR_RGB[dst[g[0]]]
            new=illuminate(old,field,g,d,refl,e,row,self.light[k],fit,film,window,self.exposure[k],shift)
            dst[g[0]]=np.rint(255*new**(1/2.2)).astype('uint8')
        return dst,int((dst!=rgb).any(axis=-1).sum())
