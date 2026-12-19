"""Three articulated surfaces, projected and depth tested in the NEX hosted runtime."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'orbit'))
import scene_turn as orbit
from mesh import m, require, digest, content, vector, smooth, unit
from projector import Actor, camera, expression, rotate_eyes, eyes, lens, shade, w, interpolate
from relief import sample

ENV=dict(os.environ,NEX_NO_UPDATE='1')


def skeleton(nex,job,action,rows=None):
    params={k:job[k] for k in ('leave','delay')}
    require(set(action)=={'nod','peak','amplitude','pace'} and
            type(action['nod']) is int and action['nod'] in (0,1)
            and type(action['peak']) is int and 41<=action['peak']<=164 and
            all(type(action[k]) in (int,float) for k in ('amplitude','pace')) and
            0<=action['amplitude']<=1.35 and .67<=action['pace']<=1.4,'spine parameters')
    if rows is None:
        rows=orbit.clock(nex,job)
    params['targets']=rows[:,1:5].tolist()
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'spine.json').write_text(orbit.packed(dict(params,**action)))
        raw=subprocess.check_output([nex.resolve(),'run',HERE/'spine.nex'],env=ENV,cwd=td,timeout=30)
    rows=np.stack([vector(line,18) for line in raw.splitlines()])
    require(rows.shape==(560,18) and np.isfinite(rows).all()
            and np.array_equal(rows[:,0],np.arange(560)//2) and
            np.array_equal(rows[:,1],np.arange(560)%2),'joint clock')
    return rows.reshape(280,2,18)


def grid(shape,start):
    faces=np.arange(np.prod(shape),dtype=np.int32).reshape(shape)[:-1,:-1]+start
    w=shape[1]
    return (faces[...,None]+[0,1,w,1,w+1,w]).ravel()


class Raster:
    def __init__(self,nex,shapes):
        self.nex=nex.resolve()
        self.files=tempfile.TemporaryDirectory()
        self.root=Path(self.files.name)
        idx=[]
        self.count=0
        self.ends=[]
        for shape in shapes:
            idx.append(grid(shape,self.count))
            self.ends.append(sum(len(t) for t in idx)//3)
            self.count+=int(np.prod(shape))
        np.concatenate(idx).astype('<f4').tofile(self.root/'i.f32')

    def close(self):
        self.files.cleanup()

    def draw(self,streams,size):
        h,w=size
        table=np.concatenate([f.reshape(-1,f.shape[-1]) for f in streams]).astype('<f4')
        count,stride=table.shape
        require(count==self.count and table.size<=1048576 and np.isfinite(table).all(),'vertex layout')
        table.tofile(self.root/'v.f32')
        subprocess.run([self.nex,'run',HERE/'raster.nex',str(w),str(h),str(stride)],
                       check=True,env=ENV,cwd=self.root,timeout=30)
        frame=np.fromfile(self.root/'out.f32','<f4').reshape(h,w,stride-1)
        require(np.isfinite(frame).all(),'projection output')
        return frame


def spin(x,z,degrees):
    angle=np.deg2rad(degrees)
    return x*np.cos(angle)+z*np.sin(angle),z*np.cos(angle)-x*np.sin(angle)


def normals(x,y,z):
    surface=np.stack((x,y,z),axis=-1)
    dy,dx=np.gradient(surface,axis=(0,1))
    return unit(np.cross(dx,dy))


class Body:
    def __init__(self,nex,mesh):
        self.mesh=mesh
        self.rig=mesh.rig
        self.info=mesh.info
        self.local=mesh.local
        self.offset=mesh.info['offset']*8
        mx,my=mesh.local(self.offset+mesh.rig['mouth'][0],mesh.rig['mouth'][1])
        self.lip=my
        # End the jaw with a rounded section under the mouth. Preserve the
        # original front coordinates. The origin of the last ring moves
        # towards the chin, independently of the cylindrical neck behind it.
        v=np.linspace(-1.53,my+.726,123)[:,None]
        arc=np.linspace(-2.34,2.34,157)[None,:]
        y=np.broadcast_to(v,(len(v),arc.shape[1]))
        width=np.interp(v,mesh.py,mesh.width)
        jaw=np.clip((v-my+.09)/.818,0,.9999)
        taper=np.sqrt(1-jaw**2)
        bottom=smooth((v-my+.08)/.77)
        x=width*np.sin(arc)*taper+bottom*mx
        depth=mesh.z[:,4:317:2]
        k=np.clip((v+88/56)*56,0,192)
        j=k.astype(int)
        z=depth[j[:,0]]*(1-k+j)+depth[np.minimum(j[:,0]+1,192)]*(k-j)
        z=z*taper+bottom*.49
        self.head=(x,y,z,arc+0*y,smooth((y+1.49)/.97))
        # Depth-separated neck and shoulder panels share a moving base.
        self.throat=np.meshgrid(np.linspace(-.79,.79,43),np.linspace(my-.02,3.1,39))
        self.coat=np.meshgrid(np.linspace(-3.1,3.1,65),np.linspace(my-.48,4.1,45))
        self.raster=Raster(nex,[x.shape,self.throat[0].shape,self.coat[0].shape])

    def surface(self,x,y,z,refx,refy,side_x,side_y,phi,skin,weight):
        # The NEX depth test works in camera space. Each vertex carries
        # frontal UV, endpoint UV, normal, longitude and two masks.
        sx,sy=self.mesh.screen(x,y)
        sx,sy=self.viewport(sx,sy)
        uv=self.mesh.screen(refx,refy)
        ab=self.mesh.screen(side_x,side_y)
        n=normals(x,y,z)
        nx,ny,nz=np.moveaxis(n,-1,0)
        c,s=self.mesh.c,self.mesh.s
        return np.stack((sx,sy,z,*uv,*ab,c*nx-s*ny,s*nx+c*ny,nz,phi,skin,weight),axis=2)

    def project(self,yaw,endpoint):
        pitch,tilt,dx,dy,neck,shoulder,breath,base=self.pose[2:10]
        x,y,z,phi,gain=self.head
        # Local yaw, nod about a pivot near the ears, then roll. All
        # material coordinates stay in the rest space of the same vertex.
        u,d=spin(x,z,yaw*gain)
        v,d=spin(y-.42,d,pitch*gain)
        u,v=spin(u,v,-tilt*gain)
        u=u+dx*gain
        v=v+.42+dy*gain
        ex,_=spin(x,z,endpoint*gain)
        skin=smooth((1.70-np.abs(phi))/.48)*gain
        head=self.surface(u,v,d+.55,x,y,ex,y,phi,skin,gain)
        x,y=self.throat
        tether=smooth((y-self.lip-.38)/.95)
        slope=np.clip(x/.79,-1,1)
        z=.38*np.sqrt(np.maximum(0,1-slope*slope))
        angle=neck*(1-tether)+shoulder*tether
        u,d=spin(x,z,angle)
        u+=dx*(1-tether)+base*tether
        v=y+dy*(1-tether)-breath*tether
        fall=smooth((y-self.lip-.06)/.46)*smooth((self.lip+1.59-y)/.58)*smooth((.79-abs(x))/.22)
        air=np.zeros_like(x)
        throat=self.surface(u,v,d-.28,x,y,air-10,air-10,air,fall*.72,fall)
        x,y=self.coat
        fall=smooth((y-self.lip-.09)/.8)*smooth((2.96-abs(x))/.85)
        z=.49*np.exp(-.5*(x/1.65)**2)-.16*abs(x)
        u,d=spin(x,z,shoulder)
        u=x+fall*(u-x+base)
        v=y-fall*breath
        air=np.zeros_like(x)
        coat=self.surface(u,v,d-1.5,x,y,air-10,air-10,air,air,fall)
        return head,throat,coat

    def rays(self,x,y,yaw,endpoint):
        # Recover the exact affine camera from the grid of centers.
        ax=(x[0,-1]-x[0,0])/(2*(x.shape[1]-1))
        ay=(y[0,-1]-y[0,0])/(2*(y.shape[1]-1))
        bx=(x[-1,0]-x[0,0])/(2*(x.shape[0]-1))
        by=(y[-1,0]-y[0,0])/(2*(y.shape[0]-1))
        det=2*(ax*by-bx*ay)
        def transform(u,v):
            a,b=u-x[0,0],v-y[0,0]
            return .5+(by*a-bx*b)/det,.5+(-ay*a+ax*b)/det
        self.viewport=transform
        fields=self.project(yaw,endpoint)
        result=self.raster.draw(fields,x.shape)
        t,_,X,Y,A,B,nx,ny,nz,phi,skin,gain=np.moveaxis(result,-1,0)
        head=(t>0)&(t<=self.raster.ends[0])
        neck=(t>self.raster.ends[0])&(t<=self.raster.ends[1])
        normal=np.stack((nx,ny,nz),axis=-1)
        # Apply the shoulder and neck motion only inside the fitted subject.
        # Fade the back of the skull towards its measured silhouette.
        coat=sample(self.matte,x,y)[...,0]
        cover=np.where(head,smooth((1.72-abs(phi))/.26)*gain,gain*smooth(coat*1.4))
        X=x+cover*(X-x)
        Y=y+cover*(Y-y)
        normal=unit(normal*cover[...,None]+np.array([0,0,1],dtype='f')*(1-cover[...,None]))
        hidden=head&(abs(phi)>np.pi/2)&(gain>.05)&(abs(yaw)>0)
        # Sample the shoulder plate under the moving mandibular contour.
        # A soft boundary in feature space prevents a staircase where
        # the depth test switches abruptly between two materials.
        import cv2
        active=head.astype('f')
        near=cv2.GaussianBlur(active,(0,0),1.8)
        u,v=self.local(x,y)
        # Extrapolate UV through the contour with the rest-space chart,
        # not a reflected triangle or an inpainted second copy of the ear.
        wrap=smooth((v+1.47)/.91)*smooth((self.lip+1.38-v)/.68)*smooth((1.86-abs(u))/.51)
        dx,dy=self.pose[4:6]
        a,b=self.mesh.screen(u-wrap*dx,v-wrap*dy)
        U,V,C,D,_,N,S,P,_=self.mesh.rays(a,b,yaw,endpoint)
        mandatory=smooth((v-self.lip-.03)/.39)
        rim=1-smooth((near-.64)/.36)*smooth((1.31-abs(phi))/.32)
        shade_mask=np.maximum(mandatory,rim)*wrap
        strength=np.maximum(mandatory,rim)*np.maximum(head,wrap)
        strength*=1-.86*smooth((v-self.lip-.77)/.64)
        def join(x,y):
            return x+(y-x)*strength
        X,Y=join(X,U),join(Y,V)
        A=np.where(head,join(A,C),C)
        B=np.where(head,join(B,D),D)
        phi=np.where(head,join(phi,P),P)
        normal=unit(normal+(N-normal)*strength[...,None])
        self.temple=smooth((abs(u)-.78)/.38)*smooth((v+1.12)/.74)*smooth((self.lip+.92-v)/.36)
        # Contact shadow under the displaced chin. The spill is later
        # modulated by the light direction and the actual neck material.
        arc=(v-self.lip-.62+(.37*(u-dx-.26*np.sin(np.deg2rad(yaw)))**2)-dy)
        self.occlusion=(smooth((arc+.11)/.21)*np.exp(-np.maximum(arc,0)*3.2)
                        *smooth((.96-abs(u-dx))/.38))
        # The forehead is an anchor for the locks. Spread the displacement
        # along the strand direction above the brow, away from the eye sockets.
        fiber=smooth((-v-.085)/.37)*smooth((abs(u)-.22)/.29)
        flow=np.stack((X-x,Y-y),axis=-1)
        spread=cv2.GaussianBlur(flow,(0,0),5.1,sigmaY=20.)
        X,Y=np.moveaxis(np.stack((x,y),axis=2)+flow+(spread-flow)*fiber[...,None],-1,0)
        self.fiber=fiber
        skin=join(skin*cover,S)
        self.edge=smooth((near-.03)/.39)*smooth((.99-near)/.36)
        skin=cv2.GaussianBlur(skin,(0,0),1.9)*shade_mask+skin*(1-shade_mask)
        n=cv2.GaussianBlur(normal,(0,0),2.6)
        normal=unit(normal+(n-normal)*shade_mask[...,None])
        self.stats=dict(layers=[int(head.sum()),int(neck.sum()),int((t>self.raster.ends[1]).sum())],
                        neck_px=float(np.mean(np.hypot(X-x,Y-y)[neck])) if neck.any() else 0.)
        require(min(self.stats['layers'])>0,'missing surface')
        return X,Y,A,B,hidden,normal,skin,phi,gain


class Performer(Actor):
    def __init__(self,nex,mesh,fields,endpoint,repair,mask,prepare):
        body=Body(nex,mesh)
        super().__init__(body,fields,endpoint,repair,mask,prepare)
        body.matte=self.matte

    def draw(self,row,mode,tail):
        self.mesh.pose=row[32:]
        x,y=camera(row)
        yaw=0. if mode=='front' else row[1]
        require(0<=yaw/self.endpoint<=1,'uncalibrated side')
        X,Y,A,B,hidden,normal,skin,phi,gain=self.mesh.rays(x,y,yaw,self.endpoint)
        uv=np.stack((X-self.stop,Y),axis=2).astype('f')
        act=np.zeros(10,'f')
        act[2:]=[row[12],row[13],.93*row[13],row[14],row[14],yaw,row[11],row[15]]
        U,V,H,K,gate,crease=expression(uv[...,0],uv[...,1],self.rig,act)
        coupled=row.copy()
        coupled[5:11]=row[44:50]
        angles=eyes(self.rig,self.style,coupled)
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
        local_x,_=self.mesh.local(A,B)
        temple=smooth((-row[27]*local_x-.24)/.45)
        weight*=.12+.88*temple
        weight*=1-smooth(gate)
        weight*=(1-self.mesh.temple*.72)*(1-.94*self.mesh.fiber)
        if mode=='geometry':
            weight[:]=0.
        use=weight>0
        if use.any():
            values=sample(self.side,A[use],B[use])
            live[use]+=weight[use,None]*(values-live[use])
        import cv2
        live+=self.mesh.edge[...,None]*(cv2.GaussianBlur(live,(0,0),1.18)-live)
        coverage=sample(self.matte,x,y)
        # The far eye travels towards the contour. The neutral silhouette
        # alone would blur this eye into the background as the nose turns.
        moving=sample(self.matte,X,Y)[...,0]
        coverage[...,0]=np.maximum(coverage[...,0],moving*gain)
        coverage[...,0]=np.maximum(coverage[...,0],smooth(skin*1.35))
        coverage[...,1]*=1-skin
        surface=np.concatenate([skin[...,None],coverage],axis=-1).astype('f')
        rgb=shade(tail(live),row,surface,normal.astype('f'),crease)
        from nocturne import full
        # A restrained blue edge from the moving window, attenuated
        # below the mandible. Expose specular reflections separately.
        wrap=smooth((.65-normal[...,2])/.59)*smooth((-normal[...,0]*row[16]+.56)/1.05)
        rim=full((wrap*skin*self.mesh.temple)[...,None])
        shadow=full(self.mesh.occlusion[...,None])
        rgb*=1-shadow*(.23+.18*row[18])
        rgb+=rim*(.009+.024*row[18])*np.array([.26,.57,1],dtype='f')
        for j,(az,el) in enumerate(angles):
            act[:2]=az,el
            lens(rgb,uv,dict(eyes=[self.rig['eyes'][j]]),
                 dict(self.style,eyes=[self.style['eyes'][j]]),[0,0],act,[*row[16:20],yaw])
        gy,gx=np.ogrid[-1:1:396j,-1:1:704j]
        rgb*=1-.235*(gx**2+gy**2)[...,None]
        require(rgb.shape==(396,704,3) and np.isfinite(rgb).all(),'exposure')
        return w.rgb8(np.maximum(rgb,0)**(1/2.2)),dict(hidden=int(hidden.sum()),side=int(use.sum()),
            coverage=float(weight[hidden].mean()) if hidden.any() else 0.,**self.mesh.stats)
