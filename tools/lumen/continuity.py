"""Project the eye ray and re-light the original portrait under the moving camera."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from chart import HERE, full, require, smooth
from light import gray, blur, support, sample
from prism_surface import pigment, vector
from volume import ENV


def sockets(nex,rows,mode='run'):
    require(mode in ('interpret','run') and 0<len(rows)<=280,'invalid eye track')
    with tempfile.TemporaryDirectory() as tmp:
        path=rows[:,[1,34,35,16,17,44,45,46,47,48,49]]
        (Path(tmp)/'socket.json').write_text(json.dumps(path.tolist(),allow_nan=False))
        raw=subprocess.check_output([nex.resolve(),mode,HERE/'socket.nex'],env=ENV,cwd=tmp,timeout=30)
    q=np.stack([vector(line,6) for line in raw.splitlines()]).reshape(len(rows),2,6)
    require(np.isfinite(q).all(),'invalid projection')
    return q


def corneas(dst,field,rig,style,row,sockets,tint):
    # The photo supplies pigment and size. Its original direction of gaze
    # and specular highlight must not follow the character into the shot.
    if row[11]>=.86:
        return 0
    u,v=field[...,0],field[...,1]
    count=0
    for side,((x,y,r,h,roll),(_,_,radius),proj) in enumerate(zip(rig['eyes'],style['eyes'],sockets)):
        i,j=np.nonzero((abs(u-x)<1.3*r)&(abs(v-y)<1.25*r))
        c,s=np.cos(roll),np.sin(roll)
        X,Y=u[i,j]-x,v[i,j]-y
        a,b=c*X+s*Y,c*Y-s*X
        strip=h*np.maximum(0,1-(a/r)**2)
        top=-strip*(1-.21*row[14]-1.85*row[11])
        base=strip*(1-.55*row[14])
        visible=smooth((b-top)/1.65)*smooth((base-b)/1.45)*(1-smooth(row[11]/.86))
        dx,dy,dz,hx,hy,shine=proj
        size=1.14*r
        # Inverse orthographic projection of a disk normal to the ray.
        # The disk contracts only parallel to the projected gaze, not
        # along the image axes. This form also works at neutral gaze.
        ex=(a-size*dx)/radius
        ey=(b-size*dy)/radius
        d=(dx*ex+dy*ey)/(dz*(1+dz))
        px,py=ex+d*dx,ey+d*dy
        rho=np.hypot(px,py)
        old=(np.clip(dst[i,j],0,255)/255.)**2.2
        level=gray(old)
        # The upper lid shades the stroma. Keep a low-intensity skylight
        # in the lower hemisphere even when the moving key is occluded.
        shade=(1-.68*field[i,j,6])*(.23+.77*smooth((b-top)/(1.55*h)))
        power=.72+.43*row[18]
        # A finite limbus and a soft pupil edge survive sampling on the far side.
        ring=smooth((rho-row[19]+.095)/.19)*smooth((1-rho)/.23)
        theta=np.arctan2(py,px)
        thread=1+.13*np.cos(27*theta+side*2.3+rho*4)+.09*np.sin(44*theta-rho*3+side)
        scatter=(.14+.20*smooth(.43+.71*py-.28*row[16]*px))*power*thread
        iris=.0019+ring[:,None]*scatter[:,None]*tint
        # Blend with the lit sclera only near the rim. Suppress the
        # pre-existing reflection inside the disk before adding the new one.
        edge=smooth((1.13-rho)/.30)
        iris=iris*shade[:,None]
        mixed=old+edge[:,None]*(.67+.31*smooth((level-.08)/.15))[:,None]*(iris-old)
        glint=np.exp(-.5*(((a-size*hx)/(.086*radius))**2+((b-size*hy)/(.105*radius))**2))
        mixed+=(glint*shade*shine*(.28+.46*row[18]))[:,None]*[.85,.93,1.]
        # A broad dim fill tracks the shot, offset from the lamp reflection.
        # The corneal apex faces the lens more strongly than the iris disk.
        fx=.68*px+.27+.25*dx+.13*row[16]
        fy=.78*py+.27+.22*dy
        sky=np.exp(-.5*((fx/.062)**2+(fy/.086)**2))
        window=np.exp(-.5*((fx/.25)**2+(fy/.150)**2))
        spec=(sky*.23+window*.024)*(.93-.67*field[i,j,6])
        mixed+=spec[:,None]*[.71,.86,1.]
        result=old+visible[:,None]*(mixed-old)
        dst[i,j]=255*np.maximum(result,0)**(1/2.2)
        count+=int((visible>.1).sum())
    return count


class Surface:
    def __init__(self,nex,tmp,chart,rows,noise):
        self.nex,self.tmp,self.chart=nex,tmp,chart
        self.sockets=sockets(nex,rows)
        self.noise=noise
        rgb=chart.image.astype('f')
        self.tint=np.asarray(pigment(chart.rig['job']['prompt'],rgb,
                        [e[:2] for e in chart.style['eyes']],chart.rig)['color'])**2.2
        # Project signed, band-limited reflectance in material coordinates.
        light=np.log(28+gray(rgb))
        chroma=rgb-gray(rgb)[...,None]
        chroma=blur(chroma,2)-blur(chroma,10)
        detail=light-blur(light,7)
        surface=np.stack([detail,chroma[...,0],chroma[...,2]],-1)
        surface.astype('<f4').tofile(tmp/'surface.f32')

    def frame(self,data,row,k):
        field=full(self.chart.sample(row))
        rig=self.chart.rig
        u,v,x,y,gate,skin,dark=field.transpose(2,0,1)
        _,face,stop,lips,_=support(field,rig)
        # Reject folds and extreme stretch where the frontal material
        # cannot explain a newly visible part of the head.
        uy,ux=np.gradient(x)
        vy,vx=np.gradient(y)
        det=ux*vy-uy*vx
        trust=smooth((det-.08)/.25)*smooth((4-det)/1.6)
        mask=face*trust*(1-stop)*(1-gate)*lips
        x0,y0,w,h=cv2.boundingRect((mask>0).astype('uint8'))
        require(w*h>0,'face outside camera')
        win=np.s_[y0:y0+h,x0:x0+w]
        coords=np.stack([x[win],y[win],mask[win]],-1)
        dst=data.astype('f')
        bands=sample(self.nex,self.tmp,np.zeros_like(dst[win]),coords)
        lum=gray(dst)
        log=np.log(28+lum)
        broad=blur(log,7)
        old=log[win]-broad[win]
        # Remove old high frequencies and add the subject's corresponding
        # frequencies once. img_surface already multiplied by coverage.
        amt=(.62-.46*self.noise)*(1-.32*dark[win])
        value=np.exp(log[win]+amt*(bands[...,0]-mask[win]*old))-28
        dst[win]+=(value-lum[win])[...,None]
        red,blue=bands[...,1],bands[...,2]
        green=-(.299*red+.114*blue)/.587
        chroma=data.astype('f')-lum[...,None]
        old_color=blur(chroma,2)-blur(chroma,10)
        dst[win]+=(.40*amt)[...,None]*(np.stack([red,green,blue],-1)-mask[win][...,None]*old_color[win])
        count=corneas(dst,field,rig,self.chart.style,row,self.sockets[k],self.tint)
        require(np.isfinite(dst).all(),'invalid colour')
        pixels=np.clip(np.rint(dst),0,255).astype('uint8')
        changed=(pixels!=data).any(-1)
        require(not (changed & (mask==0) & (stop==0)).any(),'outside facial support')
        return pixels,dict(changed=int(changed.sum()),aperture=count)
