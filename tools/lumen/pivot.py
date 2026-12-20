"""Bind the second actor's lower facial material to the pitched, rolled head."""
import subprocess
from types import SimpleNamespace

from chart import HERE,WEIGHTS,beacon,cv2,digest,full,m,np,require,smooth
from continuity import ENV


def displacement(exe,folder,points,pitch,tilt):
    data=np.ascontiguousarray(points,dtype='<f4')
    n=len(data)
    require(data.shape==(n,4) and 0<n<=198*352 and np.isfinite(data).all(),'invalid head samples')
    (folder/'pivot.f32').write_bytes(data.tobytes())
    subprocess.run([exe,'run',HERE/'pivot.nex',str(n),str(float(pitch)),str(float(tilt))],
                   cwd=folder,env=ENV,check=True,timeout=30)
    raw=(folder/'pivot-out.f32').read_bytes()
    require(len(raw)==8*n,'invalid pivot size')
    delta=np.frombuffer(raw,dtype='<f4').reshape(n,2)
    require(np.isfinite(delta).all(),'invalid pivot offsets')
    return delta


class Follower:
    """Change only the yaw-only fallback lookup, after the depth test."""
    def __init__(self,exe,body,mesh,folder):
        self.exe,self.body,self.mesh,self.folder=exe,body,mesh,folder

    def __getattr__(self,name):
        return getattr(self.mesh,name)

    def rays(self,x,y,yaw,endpoint):
        body=self.body
        pitch,tilt=body.pose[2:4]
        r=body.raster
        head=(r.ids>0)&(r.ids<=r.ends[0])
        inside=cv2.distanceTransform(head.astype('uint8'),cv2.DIST_L2,5)
        u,v=self.mesh.local(x,y)
        lip=body.lip
        w=(smooth((inside-1)/5)*smooth((v-lip+.05)/.22)*smooth((lip+.70-v)/.23)
           *smooth((1.25-np.abs(u))/.50)*smooth(abs(yaw)/22))
        self.mask=w
        take=w>0
        if take.any() and (pitch or tilt):
            points=np.stack([u[take],v[take],r.z[take]-.55,w[take]],axis=1)
            du,dv=displacement(self.exe,self.folder,points,pitch,tilt).T
            x,y=x.copy(),y.copy()
            x[take],y[take]=self.mesh.screen(u[take]+du,v[take]+dv)
        return self.mesh.rays(x,y,yaw,endpoint)

def programs():
    return {name:digest(HERE/name) for name in ('pivot.nex','pivot.py')}


class Pivot:
    """Reproduce the unmodified decoder result before accepting a correction."""
    def __init__(self,a,identity,rows,stack,folder):
        from jaw import inputs
        from finish import validate
        decoder=a.weights/'taesd_decoder.safetensors'
        validate(decoder,WEIGHTS['taesd_decoder'])
        request=SimpleNamespace(scene=a.scene,cache=a.cache,nex=a.nex,weights=a.weights,
                                actor=identity['take']['job']['pair'][1])
        _,doc,cues,role,actor=inputs(request)
        require(doc['identity']==identity and np.array_equal(rows,cues) and role==1,'different pivot take')
        self.proof=dict(version='nex-pivot/1',role=role,programs=programs(),decoder=WEIGHTS['taesd_decoder'])
        prepare,self.tail=m.decoder(decoder,request.backend)
        validate(decoder,self.proof['decoder'])
        self.player=beacon.Player(a.nex,*actor,prepare)
        self.body=self.player.mesh
        stack.callback(self.body.raster.close)
        self.original=actor[0]
        self.follow=Follower(a.nex,self.body,self.original,folder)
        self.changed=[]
        self.checked=[]

    def frame(self,k,row,source,night,eyes):
        require(row[0]==1 and row[1]!=0 and np.array_equal(night,source),'expected original reverse')
        self.body.mesh=self.original
        control,_=self.player.draw(row,'live',self.tail)
        require(np.array_equal(control,source),'different decoder replay at '+str(k))
        self.checked.append(k)
        self.body.mesh=self.follow
        corrected,_=self.player.draw(row,'live',self.tail)
        # Contain the receptive field of the decoder inside the projected
        # chin. Never transfer small relighting errors into eyes or clothing.
        support=full(smooth(self.follow.mask*4)[...,None])
        rgb=np.rint(source+support*(corrected.astype('f')-source)).astype('uint8')
        changed=(rgb!=source).any(-1)
        require(not (changed & (eyes!=night).any(-1)).any(),'pivot touches gaze')
        if not changed.any():
            return eyes
        self.changed.append(k)
        output=eyes.copy()
        output[changed]=rgb[changed]
        return output
