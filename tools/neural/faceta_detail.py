"""Phase-correct sampling of a registered native neural feature lattice."""
import subprocess
import numpy as np
from dupla import HERE, require, vector


def kernel(nex, tmp, n=1024):
    lines = subprocess.check_output([nex, 'run', HERE/'faceta.nex', str(n)],
                                    cwd=tmp,timeout=30).splitlines()
    weights = np.asarray([vector(z,6) for z in lines],dtype='f')
    require(weights.shape==(n+1,6) and np.isfinite(weights).all() and
            np.max(abs(weights.sum(axis=1)-1))<1e-6 and
            np.array_equal(weights,weights[::-1,::-1]),'invalid phase table')
    return weights


def sample(src,u,v,table):
    # u and v in feature units, not RGB. One horizontal operation per
    # distinct support row. Vertical motion belongs to the expression.
    x=np.clip(u,0,src.shape[1]-1)
    y=np.clip(v,0,src.shape[0]-1)
    ix=x.astype(np.int32)
    iy=y.astype(np.int32)
    phase=np.rint((x-ix)*(len(table)-1)).astype(np.int32)
    weights=table[phase]
    vertical=(y-iy).astype('f')
    def row(a,b,w):
        out=np.zeros((len(a),src.shape[2]),'f')
        for j in range(6):
            out+=src[b,np.clip(a+j-2,0,src.shape[1]-1)]*w[:,j,None]
        return out
    data=row(ix,iy,weights)
    m=vertical>0
    if m.any():
        bottom=row(ix[m],iy[m]+1,weights[m])
        data[m]+=vertical[m,None]*(bottom-data[m])
    return data

def luma(field):
    # Diagnostic projection only. No RGB pixels feed the feature sampler.
    import cv2
    return cv2.cvtColor(np.clip(field,0,1),cv2.COLOR_RGB2GRAY)


def register(reference,guide,eye,field):
    """Estimate subpixel lag of the coarse decoder relative to the 3D projection.

    Track a regular frontal lattice by inverse composition. The spatial
    prior prevents drift in uniform areas. A bad local patch cannot shift
    its material by an entire pixel or move a neighboring expression.
    """
    import cv2
    from vigia_motion import lookup
    cx,cy,d=eye
    # The decoder has one latent cell per eight image samples. Use a
    # five-cell horizontal pitch and adapt the row pitch to eye spacing.
    # Retain finer control for small faces. Each window is anchored to the
    # original pose, independent of phase in the projected image.
    stride=min(40,.55*d)
    radius=max(6,min(16,round(.18*d)))
    run=np.arange(-radius,radius+1,dtype='f')
    x0,y0=cx-4*stride,cy-1.625*d
    yy,xx=np.indices((8,9),dtype='f')
    xx=(x0+stride*xx).round()
    yy=(y0+d*.5*yy).round()
    # Solve the source-to-target position of each registered patch.
    pos=xx.copy()
    for _ in range(6):
        dx=lookup(field,pos+.5,yy+.5)[...,0]
        pos=xx-dx
    px=xx.ravel()
    py=yy.ravel()
    a=(px[:,None,None]+run[None,None,:]+np.zeros((1,len(run),1),'f')).reshape(-1,len(run))
    b=(py[:,None,None]+run[None,:,None]+np.zeros((1,1,len(run)),'f')).reshape(-1,len(run))
    def read(img,x,y):
        return cv2.remap(img,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).reshape(len(px),-1)
    src=read(reference,a,b)
    grad=read(cv2.Scharr(reference,cv2.CV_32F,1,0,scale=1/32),a,b)
    # A high-contrast boundary crossing one edge of the window must
    # not drive the material at its center as strongly as nearby detail.
    window=np.exp(-.5*(run/(.75*radius))**2)
    weight=np.outer(window,window).reshape(1,-1)
    normal=grad*(weight/weight.mean())
    energy=(normal*grad).sum(axis=1)
    shift=dx.ravel().copy()
    for _ in range(12):
        at=a.reshape(len(px),-1)-shift[:,None]
        err=read(guide,at.reshape(a.shape),b)-src
        shift+=.82*(normal*err).sum(axis=1)/(energy+.001)
        shift=np.clip(shift,dx.ravel()-.8,dx.ravel()+.8)
    inside=(px>=radius)&(px<512-radius)&(py>=radius)&(py<512-radius)
    confidence=np.clip((energy-.003)/.02,0,1)*inside
    shift=dx.ravel()+confidence*(shift-dx.ravel())
    return x0,y0,stride,shift.reshape(dx.shape)-dx


class Surface:
    """Move features at native spacing before TAESD's final learned convolution."""
    def __init__(self, stage, expand, readout):
        self.stage=stage
        self.expand,self.readout=expand,readout
        self.reference=expand(stage.keys[2])
        self.reference_luma=luma(readout(self.reference))
        self.table=kernel(stage.cfg.nex,stage.tmp)
        args=(*stage.eye,*stage.rig['mouth'][:3])
        raw=subprocess.check_output([stage.cfg.nex,'run',HERE/'faceta_plate.nex',*map(str,args)],
                                    cwd=stage.tmp,timeout=60)
        plate=np.array([vector(line,128) for line in raw.splitlines()],dtype='f')
        require(plate.shape==(128,128) and plate.min()>=0 and 0<plate.max()<=1,'bad support')
        self.plate=plate[...,None]
        y,x=np.indices((512,512),dtype='f')+.5
        cx,cy,d=stage.eye
        self.j,self.i=np.where((abs(x-cx)<1.68*d)&(abs(y-cy)<1.68*d))
        self.x,self.y=x[self.j,self.i],y[self.j,self.i]

    def render(self,features,proof):
        from vigia_motion import lookup
        surface=self.expand(features)
        delta=lookup(self.stage.current,self.x,self.y)
        source=self.x+delta[:,0]
        visible=np.clip(8*delta[:,2],0,1)
        alpha=visible*lookup(self.plate,source,self.y)[:,0]
        m=(abs(delta[:,0])>1e-5)&(alpha>0)
        if m.any():
            i,j=self.i[m],self.j[m]
            old=surface[j,i]
            carrier=surface if self.stage.tracking is None else self.expand(self.stage.tracking)
            x0,y0,step,guide=register(self.reference_luma,luma(self.readout(carrier)),self.stage.eye,self.stage.current)
            del carrier
            # Keep part of the local geometric derivative even on a good match.
            from articulation import interpolate
            def material(t):
                whole=np.floor(t)
                p=t-whole
                return whole+p*p*p*(10+p*(-15+6*p))
            # Interpolate only the registration residual. Transport the
            # original surface slope and curvature between anchors intact.
            diff=interpolate(guide[...,None],material((source[m]-.5-x0)/step),
                             material((j-y0)/(.5*self.stage.eye[2])))[:,0]
            guide=sample(self.reference,source[m]-.5+.95*diff,j,self.table)
            # Preserve non-negative post-ReLU state.
            surface[j,i]=old+alpha[m,None]*(np.maximum(guide,0)-old)
        if getattr(self.stage,'correct_lids',False) and self.stage.blink>0:
            from penumbra import native
            native(self.stage,surface,self.table)
        proof['support']=int(m.sum())
        return self.readout(surface)
