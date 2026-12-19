"""Decode the projected fields. Preserve set emission and turn the face through the key."""
import numpy as np

from relief import Portrait, rays, sample
from attention import coordinates
from camera import expose
from depth_take import rgb8
from nocturne import full, sources, unit
from optics import lens
from parallax import smooth
from worker import require


def focus(linear,alpha,amount):
    # Normalized convolution keeps the foreground out of the defocused set.
    # Do not mix zero-coverage pixels into a bright point source.
    import cv2
    cv2.setNumThreads(1)
    bg=smooth((.85-alpha)/.76)
    src=np.concatenate([linear*bg[...,None],bg[...,None]],axis=-1)
    blurred=cv2.GaussianBlur(src,(0,0),amount)
    light=blurred[...,:3]/np.maximum(.001,blurred[...,3:])
    return linear+bg[...,None]*(.68*light-linear)


def develop(image,normal,surface,signal,side):
    direction,_,beam=sources(signal)
    # One lamp traverses both angles. A cooler bounce comes from the tracks.
    cool=unit(np.array([-side*1.3,-.58,.56],dtype='f'))
    view=np.array([0,0,1],dtype='f')
    skin,actor,slope=np.moveaxis(surface,-1,0)
    n=normal
    key=np.maximum(0,n@direction)
    blue=np.maximum(0,n@cool)
    specular=np.maximum(0,n@unit(view+direction))**36
    # At grazing angles a thin line of warm light catches the moving silhouette.
    hair=smooth(abs(slope)*27)*smooth(.82-skin)
    edge=hair*np.maximum(0,.48+.52*np.sign(slope)*direction[0])
    warm=np.array([1.,.64,.36],dtype='f')
    fill=np.array([.16,.49,.97],dtype='f')
    lit=(.11+.63*blue[...,None])*fill+(.58+.69*beam)*key[...,None]*warm
    lit+=(.15+.045*beam)*np.array([.86,.79,.82],dtype='f')
    spec=(.025+.023*beam)*specular[...,None]*warm
    weight=np.minimum(1.,skin*.92+.33*actor)[...,None]
    room=np.array([.36,.43,.59],dtype='f')
    albedo=np.clip(image,0,1)**2.2
    response=full(lit*weight+room*(1-weight))
    flare=full(spec*weight+edge[...,None]*warm*(.045+.085*beam))
    alpha=full(actor[...,None])[...,0]
    free=1-full(weight)
    vivid=smooth((albedo.max(axis=2)-.26)/.58)[...,None]*free
    response+=(1-response)*vivid
    linear=albedo*response+flare*np.minimum(1.,albedo*8+.04)
    return linear,alpha


class Frame:
    def __init__(self,item,fields,prepare):
        self.info=item['info']
        field,mask,closed,mouth=fields
        self.main=prepare(field)
        self.face=None
        if closed is not None:
            self.face=Portrait(self.info,mask)
            self.closed=prepare(closed)
            self.mouth=prepare(mouth) if mouth is not None else None

    def perform(self,camera,row,mode,decode,drops):
        which=int(camera[1])
        x,y=rays(camera,which,row)
        mask=None
        step,residual=1.,0.
        if which==0:
            rgb=decode(sample(self.main,x,y))
            linear=np.clip(rgb,0,1)**2.2
            linear*=np.array([.83,.77,.79],dtype='f')
        else:
            head=self.face
            r=row.copy()
            if mode=='still':
                r[:]=0
            uv,normal,surface,step,residual=head.inverse(r,x-head.offset,y)
            u,v=uv[...,0],uv[...,1]
            # The additional neural expression already contains lip lift.
            if mode=='neural':
                r[3:5]*=.17
            X,Y,shut_x,shut_y,gate=coordinates(u,v,head.rig,r[:10])
            if mode!='neural' and r[3]>0:
                # The near and far cheek do not lift at the same rate.
                cx,cy,radius,angle=head.rig['mouth']
                c,s=np.cos(angle),np.sin(angle)
                p=((X-cx)*c+(Y-cy)*s)/radius
                h=((Y-cy)*c-(X-cx)*s)/radius
                delta=.142*radius*r[3]*np.exp(-4.2*(abs(p)-.925)**2-2.17*h*h)
                X-=s*delta
                Y+=c*delta
            live=sample(self.main,X+head.offset,Y)
            if r[8]:
                use=gate>0
                alt=sample(self.closed,shut_x[use]+head.offset,shut_y[use])
                live[use]+=gate[use,None]*(alt-live[use])
            if mode=='neural' and r[12]:
                cx,cy,rad,_=head.rig['mouth']
                alpha=smooth((2.9-((X-cx)/rad)**2-((Y-cy)/(.83*rad))**2)/1.35)
                use=alpha>0
                alt=sample(self.mouth,X[use]+head.offset,Y[use])
                live[use]+=(alpha[use,None]*r[12])*(alt-live[use])
            image=decode(live)
            signal=[*camera[3:7],r[7]]
            linear,mask=develop(image,normal,surface,signal,1 if which==1 else -1)
            linear=focus(linear,mask,4.8+1.1*camera[2])
            style=dict(head.style,pigment=[.76,.57,.41,.39])
            lens(linear,uv,head.rig,style,[0,0],r,signal)
        if drops is not None:
            # A short exposure and a separate reverse-angle rain field.
            streaks=drops.copy()
            streaks[:,0]*=704/512
            streaks[:,1]*=396/512
            streaks[:,2:4]*=.73
            if which==2:
                streaks[:,0]=704-streaks[:,0]
                streaks[:,2]*=-1
            expose(linear,streaks,float(camera[5])*.63,mask)
        gy,gx=np.ogrid[-1:1:396j,-1:1:704j]
        linear*=1-.214*(gx**2+gy**2)[...,None]
        require(linear.shape==(396,704,3) and np.isfinite(linear).all(),'invalid exposure')
        return rgb8(np.maximum(linear,0)**(1/2.2)),step,residual
