"""Eye-local cheek contact and penumbra from the two stage lamps."""
import json
import subprocess

from chart import HERE,np,require,smooth
from continuity import ENV

Q=np.linspace(-1.,1.,129)


class Rim:
    def __init__(self,curve,spec,lights,turn,variant):
        self.bump=curve[:,0]-curve[:,3] if variant!='sombra' else None
        self.top=curve[:,1:3]
        radius,height=spec[:2]
        # Project finite-source radius into units of lid height. A small
        # diffusion term keeps the contact shadow soft on a tiny globe.
        self.width=.22+.11*radius*lights[:,4]/(height*np.maximum(.28,lights[:,2]))
        weights=lights[:,3]*np.clip(lights[:,2]/.28,0,1)
        self.energy=.46*turn*weights/(.09+weights.sum()) if variant!='borde' else None

    def edge(self,q):
        return np.interp(q,Q,self.bump,left=0.,right=0.) if self.bump is not None else 0.

    def shade(self,q,b,gate):
        if self.energy is None:
            return 1.
        loss=np.zeros_like(b,dtype=float)
        for j,energy in enumerate(self.energy):
            cut=np.interp(q,Q,self.top[:,j])
            loss+=energy*smooth(.5+(cut-b)/(2*self.width[j]))
        return 1.-gate*loss


def curves(exe,tmp,pose,specs,lights,mode='run'):
    require(mode in ('run','interpret') and len(specs)==len(lights)==2,'invalid socket input')
    (tmp/'arc.json').write_text(json.dumps([pose,specs,np.asarray(lights).tolist()],allow_nan=False))
    subprocess.run([exe,mode,HERE/'arc.nex'],cwd=tmp,env=ENV,timeout=30,check=True)
    out=np.fromfile(tmp/'arc.f32','<f4').reshape(2,129,4)
    require(np.isfinite(out).all() and np.all((out[:,:,0]>=0)&(out[:,:,0]<=out[:,:,3])&
                                             (out[:,:,3]<=.220001)),
            'invalid socket response')
    return out


def project(lens,k,variant):
    require(variant in ('borde','sombra','ambos'),'unknown lid variant')
    yaw,lift=lens.rows[k,[1,14]].tolist()
    turn=smooth(abs(yaw)/22)
    if turn==0 or (variant=='borde' and lift==0):
        return None
    specs=[[fit[0]/eye[2],eye[3]/eye[2],angle,ctrl[3]] for eye,fit,angle,ctrl in
           zip(lens.chart.rig['eyes'],lens.fits,lens.angles,lens.controls[k],strict=True)]
    lights=np.asarray(lens.light[k])
    data=curves(lens.nex,lens.tmp,[yaw,lift],specs,lights)
    return [Rim(c,s,lights,turn,variant) for c,s in zip(data,specs,strict=True)]
