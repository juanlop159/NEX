"""Project both actors inside one decoder field, then expose through a shared lens."""
import numpy as np

from plate import m, w, require
from relief import Portrait, sample
from attention import coordinates
from nocturne import full, unit, sources
from parallax import smooth
from depth_take import rgb8
from expose import focus
from optics import lens


def expression(u,v,rig,row):
    X,Y,A,B,blink=coordinates(u,v,rig,row[:10])
    x,y,r,theta=rig['mouth']
    c,s=np.cos(theta),np.sin(theta)
    p=((u-x)*c+(v-y)*s)/r
    h=((v-y)*c-(u-x)*s)/r
    corner=row[3]+(row[4]-row[3])*smooth(.5+p)
    lift=r*.084*corner*np.exp(-4.7*(abs(p)-.96)**2-2.47*h*h)
    # Track the cheek towards the cheekbone. The upper lip has a smaller excursion.
    pad=np.exp(-3.4*(abs(p)-1.28+.29*h)**2-1.25*(h+.74)**2)
    lift+=r*.138*row[6]*pad
    X-=s*lift+.043*row[6]*r*p*pad
    Y+=c*lift
    crease=np.zeros_like(X)
    for side,(x,y,r,t,angle) in zip((-1,1),rig['eyes']):
        c,s=np.cos(angle),np.sin(angle)
        a=side*((u-x)*c+(v-y)*s)/r
        b=((v-y)*c-(u-x)*s)/r
        # Lift tissue below each lower lid and bunch it at the lateral canthus.
        amount=row[6]*(1-row[8])
        delta=.146*r*amount*np.exp(-1.43*(a-.38)**2-3.1*(b-.78)**2)
        delta+=.17*r*row[2]*np.exp(-.92*(a+.41)**2-4*(b+1.1)**2)
        X-=delta*s
        Y+=delta*c
        fold=b-.49+.13*a*a
        crease+=amount*(.12*np.exp(-62*(fold-.13)**2)-.18*np.exp(-89*fold**2))*np.exp(-1.4*(a-.54)**2)
    return X,Y,A,B,blink,crease


def light(normal,surface,signal,crease,club):
    key,fill,power=sources(signal[:4].tolist()+[0])
    skin,mask,slope=np.moveaxis(surface,-1,0)
    n=normal
    amber=np.array([1,.61,.32] if club else [1,.74,.54],dtype='f')
    edge=np.array([.92,.26,.10] if club else [.13,.50,1],dtype='f')
    # Independently moving key and bounce, plus traffic-light spill across the cabin.
    bounce=np.maximum(0,n@fill)
    cosine=np.maximum(0,n@key)
    gloss=np.maximum(0,n@unit(key+np.array([0,0,1],dtype='f')))**40
    lit=(.105+.55*bounce[...,None])*edge+(.50+.74*power)*cosine[...,None]*amber
    lit+=np.array([.165,.143,.154],dtype='f')
    if not club:
        traffic=np.array([1,.15,.05],dtype='f')*(1-signal[4])+np.array([.05,.91,.72],dtype='f')*signal[4]
        lit+=np.maximum(0,n@unit(np.array([.97,.4,.32],dtype='f')))[...,None]*traffic*.42
    rim=smooth(abs(slope)*30)*smooth(.84-skin)*np.maximum(0,.55+.45*np.sign(slope)*key[0])
    alpha=np.minimum(1.,skin*.93+.34*mask)[...,None]
    weight=alpha*lit*(1+crease[...,None])
    flare=(.026+.032*power)*gloss[...,None]*amber*alpha+rim[...,None]*amber*(.025+.063*power)
    return np.concatenate([weight,flare,alpha,mask[...,None]],axis=2)


class Stage:
    def __init__(self,people,z,lids,prepare,club):
        self.main=prepare(z)
        self.closed=prepare(lids)
        self.actors=[(Portrait(p['info'],w.pad(p['local'],0)),np.array(p['offset'])*8)
                     for p in people]
        # Soften displacement gradients where the moving jaw meets the set.
        # Filter geometry once in actor space, never the rendered pixels.
        import cv2
        for head,_ in self.actors:
            space=np.concatenate([head.space,head.follow[...,None]],axis=-1)
            soft=cv2.GaussianBlur(space,(0,0),10.)
            mix=smooth((1.31-head.alpha)/.52)
            space+=mix[...,None]*(soft-space)
            head.space,head.follow=space[...,:3],space[...,3]
        self.club=club
        self.y,self.x=np.indices((198,352),dtype='f')*2+1

    def frame(self,k,controls,mode,decode):
        cam=controls[0][k]
        x=(self.x-352)/cam[5]+384+cam[6]
        y=(self.y-198)/cam[5]+246+cam[7]
        require(x.min()>=0 and x.max()<768 and y.min()>=0 and y.max()<512,'overscan')
        ocular,fields,lighting=[],[],[]
        minimum,residual=1.,0.
        for i,(head,(ox,oy)) in enumerate(self.actors):
            row=controls[1+i][k].copy()
            if mode=='still':
                row[:]=0
            elif mode=='lips':
                row[[2,5,6]]=0
            col=slice(176*i,176*(i+1))
            a,b=x[:,col]-ox,y[:,col]-oy
            uv,normal,surface,step,error=head.inverse(row,a,b)
            minimum,residual=min(minimum,step),max(residual,error)
            X,Y,A,B,gate,crease=expression(uv[...,0],uv[...,1],head.rig,row)
            fade=smooth((abs(self.x[:,col]-352)-9)/29)
            field=sample(self.main,a+ox+(X-a)*fade,b+oy+(Y-b)*fade)
            use=gate>0
            if use.any():
                alt=sample(self.closed,A[use]+ox,B[use]+oy)
                field[use]+=gate[use,None]*(alt-field[use])
            fields.append(field)
            lighting.append(light(normal,surface,cam,crease,self.club)*fade[...,None])
            ocular.append((head,uv,row))
        albedo=np.clip(decode(np.concatenate(fields,axis=1)),0,1)**2.2
        env=full(np.concatenate(lighting,axis=1))
        room=np.array([.58,.40,.35] if self.club else [.34,.43,.59],dtype='f')
        vivid=smooth((albedo.max(axis=2)-.24)/.55)[...,None]
        response=env[...,:3]+(1-env[...,6:7])*(room+(1-room)*vivid)
        rgb=albedo*response+env[...,3:6]*np.minimum(1,albedo*9+.04)
        rgb=focus(rgb,env[...,7],3.9+.9*cam[2])
        import cv2
        for i,(head,uv,row) in enumerate(ocular):
            block=rgb[:,352*i:352*(i+1)]
            style=dict(head.style,pigment=[.71,.55,.39,.39])
            lens(block,uv,head.rig,style,[0,0],row,[*cam[:4],row[7]])
            depth=abs(i-cam[8])
            blur=cv2.GaussianBlur(block,(0,0),1.44)
            block+=.45*depth**2*(blur-block)*env[:,352*i:352*(i+1),7:8]
        gy,gx=np.ogrid[-1:1:396j,-1:1:704j]
        rgb*=1-.25*(gx**2+gy**2)[...,None]
        require(rgb.shape==(396,704,3) and np.isfinite(rgb).all(),'exposure')
        return rgb8(np.maximum(rgb,0)**(1/2.2)),minimum,residual
