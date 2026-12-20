"""Separate mapping of the posterior iris and the anterior wet reflection."""
import subprocess

from cap import DEPTH,INDEX,SCALE
from chart import HERE,np,require
from continuity import ENV

MAG=SCALE/(1-DEPTH*(1-1/INDEX))


def isolate(nex,tmp,original,corrected,mode='run'):
    require(original.ndim==2 and original.shape==corrected.shape and original.shape[1]==6
            and 0<len(original)<=174762 and mode in ('run','interpret'),'invalid layer pair')
    result=original.copy()
    # Outside the disc there can be no transmission change. Only marshal
    # potentially active samples. The actual radius and taper belong to NEX.
    active=(original[:,5]>0)&(corrected[:,5]>0)
    for hits in (original,corrected):
        require(np.isfinite(hits).all() and np.all((hits[:,5]>=0)&(hits[:,5]<=1)),
                'invalid incidence')
        active&=np.max(np.abs(hits[:,:2]),axis=1)<=.8/MAG
    if not active.any():
        return result
    layers=np.hstack([x[active][:,[0,1,5]] for x in (original,corrected)])
    layers.astype('<f4').tofile(tmp/'layers.f32')
    subprocess.run([nex,mode,HERE/'stroma.nex',str(len(layers)),str(MAG)],
                   cwd=tmp,env=ENV,timeout=30,check=True)
    xy=np.fromfile(tmp/'inner.f32','<f4').reshape(-1,2)
    require(len(xy)==len(layers) and np.isfinite(xy).all(),'bad inner layer')
    # The VM's numeric packing can canonicalize -0.0 to +0.0. Retain
    # untouched coordinates bit-for-bit, including a signed zero.
    result[active,:2]=np.where(xy==layers[:,:2],layers[:,:2],xy)
    return result


def split_trace(lens,k,grids,controls,rays,*,replay=False):
    from cap import trace
    raw=[g[-1] for g in grids]
    outer,lights=trace(lens.nex,lens.tmp,raw,controls,stage=(lens.light[k],lens.angles),separate=True)
    if all(np.array_equal(x.astype('<f4'),y.astype('<f4')) for x,y in zip(raw,rays)):
        return (outer,outer,lights) if replay else (outer,lights)
    inner=trace(lens.nex,lens.tmp,rays,controls)
    # One NEX call for both eyes. The angle, normal and validity used for
    # shadowing stay those of the original intersection, even near a lid.
    result=isolate(lens.nex,lens.tmp,np.vstack(outer),np.vstack(inner))
    pair=np.split(result,[len(outer[0])])
    return (outer,pair,lights) if replay else (pair,lights)
