"""Two-source relighting of an articulated portrait. No detector on rendered frames."""
import json
import subprocess

import cv2
import numpy as np

from chart import HERE, full, require, smooth
from continuity import sockets, vector, pigment, ENV
from light import gray, blur, sample, support


def lamps(nex,tmp,rows,mode='run'):
    require(mode in ('run','interpret') and 0<len(rows)<=280,'bad exposure control')
    schedule=rows[:,[16,17,18,52,1,34,35]].copy()
    schedule[:,3]=abs(schedule[:,3])  # signed fog displacement
    (tmp/'night.json').write_text(json.dumps(schedule.tolist(),allow_nan=False))
    raw=subprocess.check_output([nex.resolve(),mode,HERE/'scatter.nex'],cwd=tmp,env=ENV,timeout=30)
    out=np.stack([vector(line,10) for line in raw.splitlines()]).reshape(len(rows),2,5)
    require(np.isfinite(out).all(),'non-finite light')
    return out


def limbus(photo,eye,radius):
    """Fit a dark-to-light edge on three arcs, ignoring the upper lashes."""
    x,y,w,h,_=eye
    theta=np.deg2rad(np.arange(-35,36,5)[:,None]+[0,90,180]).T.flatten()
    xx,yy,rr=np.meshgrid(np.arange(np.ceil(x-.56*w),x+.56*w+1),
                         np.arange(np.ceil(y-.78*h),y+.78*h+1),np.linspace(.73,1.25,12)*radius)
    u,v,r=[f.reshape(-1,1) for f in (xx,yy,rr)]
    im=blur(photo,.8)
    def arc(scale):
        return cv2.remap(im,(u-.5+scale*r*np.cos(theta)).astype('f'),
                         (v-.5+scale*r*np.sin(theta)).astype('f'),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    d=arc(1.15)-arc(.85)
    strength=np.clip(np.linalg.norm(d,axis=-1)/np.sqrt(3)+.55*gray(d),0,95)
    left,low,right=strength.reshape(len(u),3,-1).mean(-1).T
    ends=np.minimum(left,right)
    score=.32*ends+.38*low+.15*(left+right)+.25*np.minimum(ends,low)
    penalty=2*((u-x)/(.56*w))**2+3*((v-y)/(.78*h))**2+14*((r-radius)/(.27*radius))**2
    best=np.argmax(score-penalty[:,0])
    cx,cy,rad=[a[best,0] for a in (u,v,r)]
    # Take pigment detail, not the source pupil position or catchlight.
    yy,xx=np.ogrid[:512,:512]
    ring=np.hypot(xx+.5-cx,yy+.5-cy)/rad
    lum=gray(photo)
    rim=(ring>.54)&(ring<.94)&(abs(yy+.5-cy)<.42*rad)
    median=np.median(lum[rim])
    texture=np.clip((lum-blur(lum,1.5))/(median+28),-.3,.3)
    texture*=smooth((lum-6)/13)*smooth((median+50-lum)/33)
    return cx,cy,rad,texture


def eye_pass(dst,field,rig,row,rays,lights,tint,fits):
    """Rebuild each *open* aperture in one layer, including the old pupil site."""
    if row[11]>=.86:
        return 0
    u,v=field[...,:2].transpose(2,0,1)
    count=0
    key,fill=lights
    for side,((x,y,r,h,t),proj,fit) in enumerate(zip(rig['eyes'],rays,fits)):
        i,j=np.nonzero((abs(u-x)<1.4*r)&(abs(v-y)<1.2*r))
        c,s=np.cos(t),np.sin(t)
        X,Y=u[i,j]-x,v[i,j]-y
        a,b=c*X+s*Y,c*Y-s*X
        q=a/r
        strip=h*np.maximum(0,1-q*q)
        top=-strip*(1-.21*row[14]-1.85*row[11])
        base=strip*(1-.55*row[14])
        # A wet lid is not a cutout. Keep the lash line and the warm
        # corner, transitioning gradually through the meniscus.
        aperture=smooth((b-top)/(.53*h))*smooth((base-b)/(.46*h))*smooth((1.-abs(q))/.39)
        open_eye=aperture*(1-smooth(row[11]/.86))
        if not np.any(open_eye):
            continue
        dx,dy,dz,hx,hy,shine=proj
        cx,cy,radius,texture=fit
        size=1.14*r
        ex=(a-size*dx)/radius
        ey=(b-size*dy)/radius
        d=(dx*ex+dy*ey)/(dz*(1+dz))
        px,py=ex+d*dx,ey+d*dy
        rho=np.hypot(px,py)
        grain=cv2.remap(texture,(cx+radius*px-.5).astype('f')[:,None],
                         (cy+radius*py-.5).astype('f')[:,None],cv2.INTER_LINEAR)[:,0]
        # Estimate sclera exposure from the surrounding lid, not from the
        # baked iris. Respect shadow from the face and from the upper lid.
        old=(np.clip(dst[i,j],0,255)/255)**2.2
        rim=(np.abs(q)<.78)&(b>base+.3*h)&(b<base+1.15*h)
        skin=np.median(gray(old[rim])) if rim.any() else .1
        visibility=1-.72*field[i,j,6]
        shade=.16+.84*smooth((b-top)/(1.76*h))
        flux=.028+.24*min(.55,skin)+.097*key[3]*visibility+.074*fill[3]
        white=flux*(1-.69*np.minimum(1,q*q))*shade
        # The eye sits in an existing exposure. Low-pass the boundary
        # response rather than copying the old pupil or point highlights.
        whites=np.clip(gray(old)/np.maximum(white,.01),.16,2.1)
        white*=.54+.46*whites
        globe=white[:,None]*[1.12,1.,.97]
        stroma=smooth((rho-row[19]+.065)/.13)*smooth((1-rho)/.22)
        scatter=(.090+.20*smooth(.49+.65*py-.26*row[16]*px))*(.60+key[3]*visibility)
        iris=.0027+stroma[:,None]*scatter[:,None]*(1+grain[:,None])*tint
        mix=smooth((1.15-rho)/.30)
        layer=globe+mix[:,None]*(iris*shade[:,None]-globe)
        # One warm area source and one dim, broader window. Use the same
        # corneal normal and occlusion as the face. Floor the footprint
        # so a subpixel glint does not flicker on the foreshortened side.
        sigma=np.hypot(size*key[4],.66)
        glint=np.exp(-.5*(((a-size*hx)/sigma)**2+((b-size*hy)/(1.27*sigma))**2))
        layer+=(glint*visibility*shine*shade*(.41+.64*row[18]))[:,None]*[1.,.87,.66]
        wx=.19*fill[0]-.25*dx-.32
        wy=.29*fill[1]-.115
        window=np.exp(-.5*(((px-wx)/.135)**2+((py-wy)/.166)**2))
        core=np.exp(-.5*(((px-wx)/.070)**2+((py-wy)/.090)**2))
        layer+=((.12*window+.55*core)*(.66+.34*shade)*(.59+fill[3]))[:,None]*[.71,.85,1.]
        meniscus=np.exp(-.5*((base-b-1.15)/.51)**2)*smooth((.94-abs(q))/.7)
        layer+=(meniscus*flux*.30)[:,None]*[.71,.86,1.]
        weight=open_eye*(.61+.39*mix)
        blended=old+weight[:,None]*(layer-old)
        dst[i,j]=255*np.maximum(blended,0)**(1/2.2)
        count+=int((open_eye>.1).sum())
    return count


def weave(lum):
    # Reject near-Nyquist vertical striping with a zero-DC, fourth-order
    # residual. Isotropic detail and horizontal features are protected.
    k=np.float32([1,-4,6,-4,1])/16
    low=np.float32([.06,.24,.40,.24,.06])
    h=cv2.sepFilter2D(lum,-1,k,low)
    v=cv2.sepFilter2D(lum,-1,low,k)
    x,y=[np.sqrt(np.maximum(0,blur(t*t,3))) for t in (h,v)]
    return .86*h*smooth((x-.75)/1.35)*smooth((x/(y+.07)-1.3)/1.5)


class Night:
    def __init__(self,nex,tmp,chart,rows,noise):
        self.nex,self.tmp,self.chart=nex,tmp,chart
        self.rays=sockets(nex,rows)
        self.lamps=lamps(nex,tmp,rows)
        self.noise=noise
        rgb=chart.image.astype('f')
        self.tint=np.asarray(pigment(chart.rig['job']['prompt'],rgb,
                      [e[:2] for e in chart.style['eyes']],chart.rig)['color'])**2.2
        self.fits=[limbus(rgb,e,r) for e,(_,_,r) in zip(chart.rig['eyes'],chart.style['eyes'])]
        # Local contrast and colour retain the actor's original markings.
        y=gray(rgb)
        log=np.log(28+y)
        colour=rgb-y[...,None]
        band=blur(colour,2)-blur(colour,10)
        np.stack([log-blur(log,7),band[...,0],band[...,2]],-1).astype('<f4').tofile(tmp/'surface.f32')

    def frame(self,data,row,k):
        field=full(self.chart.sample(row))
        rig=self.chart.rig
        u,v,x,y,gate,skin,dark=field.transpose(2,0,1)
        keep,face,stop,lips,_=support(field,rig)
        uy,ux=np.gradient(x)
        vy,vx=np.gradient(y)
        det=ux*vy-uy*vx
        trust=smooth((det-.08)/.25)*smooth((4-det)/1.6)
        mask=keep*trust
        x0,y0,w,h=cv2.boundingRect((mask>0).astype('uint8'))
        require(w*h>0,'face outside camera')
        win=np.s_[y0:y0+h,x0:x0+w]
        coords=np.stack([x[win],y[win],mask[win]],-1)
        dst=data.astype('f')
        bands=sample(self.nex,self.tmp,np.zeros_like(dst[win]),coords)
        lum=gray(dst)
        log=np.log(28+lum)
        old=log[win]-blur(log,7)[win]
        amount=(.60-.42*self.noise)*(1-.32*dark[win])
        gain=amount*(bands[...,0]-mask[win]*old)
        dst[win]+=(np.exp(log[win]+gain)-28-lum[win])[...,None]
        red,blue=bands[...,1],bands[...,2]
        green=-(.299*red+.114*blue)/.587
        chroma=data.astype('f')-lum[...,None]
        color=blur(chroma,2)-blur(chroma,10)
        dst[win]+=(.40*amount)[...,None]*(np.stack([red,green,blue],-1)-mask[win][...,None]*color[win])
        # Restrict the light wrap to the interior of the actual depth
        # silhouette and the measured actor matte, excluding the mouth.
        body=self.chart.body
        ids=body.raster.ids
        head=full(((ids>0)&(ids<=body.raster.ends[0])).astype('f'))
        # The padded matte is half the chart resolution. Its pixel
        # centres are at (1,1), (3,1), ... in original material space.
        matte=cv2.remap(body.matte[...,0],(u+body.offset-1)*.5,(v-1)*.5,cv2.INTER_LINEAR)
        interior=smooth((blur(head,2)-.45)/.50)*smooth((matte-.16)/.68)*lips*(1-stop)
        gy,gx=np.gradient(blur(head,6))
        rim=np.clip(17*np.maximum(0,-gx-.34*gy),0,1)
        key,fill=self.lamps[k]
        bounce=interior*(.055*rim+.009*dark)*(.53+fill[3])
        dst+=(bounce*(1-lum/255))[:,:,None]*[61.,134.,244.]
        striping=weave(gray(dst))*interior
        dst-=striping[...,None]
        count=eye_pass(dst,field,rig,row,self.rays[k],self.lamps[k],self.tint,self.fits)
        require(np.isfinite(dst).all(),'invalid exposure')
        pixels=np.clip(np.rint(dst),0,255).astype('uint8')
        diff=(pixels!=data).any(-1)
        allowed=(mask>0)|(stop>0)|(interior>0)
        require(allowed.any() and not (diff&~allowed).any(),'outside actor')
        return pixels,dict(changed=int(diff.sum()),aperture=count,protected=int((~allowed).sum()),
                           weave=int((abs(striping)>.5).sum()),rim=int((bounce>.005).sum()))
