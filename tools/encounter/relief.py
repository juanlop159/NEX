"""Orthographic, three-axis projection of a fitted relief. All distances are pixels."""
import numpy as np

from wide import pad
from articulation import interpolate
from camera import rigged_head
from parallax import smooth
from worker import require


def rotation(yaw,pitch,roll):
    a,b,c=np.deg2rad([yaw,pitch,roll])
    x,y,z=np.cos([a,b,c])
    s,t,u=np.sin([a,b,c])
    return (np.array([[z,-u,0],[u,z,0],[0,0,1]]) @
            np.array([[1,0,0],[0,y,t],[0,-t,y]]) @
            np.array([[x,0,s],[0,1,0],[-s,0,x]])).astype('f')


def sample(field,u,v):
    return interpolate(field,(u-1)*.5,(v-1)*.5)


class Portrait:
    def __init__(self,info,mask):
        self.rig=info['fit']['rig']
        self.style=info['fit']['style']
        i=info['offset']
        self.offset=8*i
        head,alpha=rigged_head(self.rig,mask[:,i:i+64])
        self.head=head
        self.alpha=alpha
        a,b=self.rig['eyes']
        self.distance=b[0]-a[0]
        self.cy=(a[1]+b[1])/2
        # Pivot behind the bridge. Taper turns toward the neck, hair and ears.
        x,y=head.x,head.y
        fade=smooth(np.minimum(y-1,511-y)/72)*smooth(np.minimum(x-1,511-x)/54)
        self.space=np.stack(((x-head.pivot)*head.weight,(y-self.cy)*head.weight,
                            head.depth),axis=2)*fade[...,None]
        self.follow=alpha*fade
        self.surface=np.stack([head.face,alpha],axis=2)
        self.slope=np.gradient(alpha,axis=1)*.5

    def forward(self,row):
        R=rotation(row[7],row[10],row[11])
        move=self.space@(R[:2,:]-np.eye(3,dtype='f')[:2]).T
        move+=self.follow[...,None]*np.asarray(row[13:15],dtype='f')
        dy,dx=np.gradient(move,2.,axis=(0,1))
        a,b=1+dx[...,0],dy[...,0]
        c,d=dx[...,1],1+dy[...,1]
        det=a*d-b*c
        minimum=float(det.min())
        require(minimum>.12 and a.min()>.12 and d.min()>.12,'fold in head projection')
        jac=np.stack((d,-b,-c,a),axis=2)/det[...,None]
        return np.concatenate([move,jac],axis=2),R,minimum

    def inverse(self,row,x,y):
        field,R,minimum=self.forward(row)
        # Damped Newton inversion on the two-dimensional feature lattice.
        # Re-evaluate the displacement at the recovered point as a hard check.
        u,v=x.copy(),y.copy()
        for _ in range(5):
            g=sample(field,u,v)
            ex,ey=u+g[...,0]-x,v+g[...,1]-y
            u-=g[...,2]*ex+g[...,3]*ey
            v-=g[...,4]*ex+g[...,5]*ey
        state=sample(np.concatenate((field[...,:2],self.head.normal,self.surface,
                                     self.slope[...,None]),axis=-1),u,v)
        residual=float(np.hypot(u+state[...,0]-x,v+state[...,1]-y).max())
        require(residual<.06,'head inverse failed')
        normal=state[...,2:5]@R.T
        return np.stack((u,v),axis=2),normal,state[...,5:],minimum,residual


def rays(camera,role,row):
    _,_,phase,_,_,_,_,_,zoom=camera
    y,x=np.indices((198,352),dtype='f')*2+1
    if role==0:
        # Slow pan following the passing train.
        u=(x-352)/zoom+373+22*phase
        v=(y-198)/zoom+256
    else:
        sign=1 if role==1 else -1
        swing=.6*row[15]
        u=(x-352)/zoom+384+sign*(4.5-9*phase)+.95*swing
        v=(y-198)/zoom+243+1.25*swing
    require(0<=u.min() and u.max()<768 and 0<=v.min() and v.max()<512,'overscan')
    return u,v
