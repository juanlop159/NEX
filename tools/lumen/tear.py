"""Re-light the wet surface without preserving an old bright reflection."""
import subprocess

import numpy as np

from chart import HERE,full,require,smooth
from cap import LINEAR_RGB
from lighting import shadow
from continuity import ENV
from eyelid import Patch
from light import gray


def window_shadow(body,row):
    # Stationary window in scatter.nex, before camera roll. The depth
    # march uses a lamp plane at z=.87. Keep the x/z and y/z slopes.
    raster=body.raster
    occupied=(raster.ids>0)&(raster.ids<=raster.ends[1])
    angle=np.deg2rad(row[24])
    c,s=np.cos(angle),np.sin(angle)
    lamp=(.87/.54)*np.array([1.63*c+.66*s,1.63*s-.66*c])
    mask=shadow(raster.z,occupied,body.mesh.scale*row[21]*.5,lamp)
    return full(mask)


def opening(nex,tmp,patches,mode='run'):
    require(len(patches)==2 and mode in ('run','interpret'),'invalid reflection patches')
    args=[]
    for i,(v,r) in enumerate(patches):
        h,w=v.shape
        args.extend([str(w),str(h),str(r)])
        v.astype('<f4').tofile(tmp/f'luma{i}')
    subprocess.run([nex.resolve(),mode,HERE/'tear.nex',*args],cwd=tmp,env=ENV,
                   check=True,timeout=45)
    out=[]
    for i,(v,_) in enumerate(patches):
        gain=np.fromfile(tmp/f'transmit{i}','<f4').reshape(v.shape)
        require(np.all((gain>=0)&(gain<=1)),'invalid film transmittance')
        out.append(gain)
    return out


def prepare(nex,tmp,rgb,field,grids,eyes,controls):
    patches=[]
    areas=[]
    for pts,*_ in grids:
        i,j=pts
        # Match the opening to the actual projected eye width. Two
        # radii of padding cover the complete erosion/dilation support.
        radius=int(np.clip(round((j.max()-j.min()+1)/17),2,5))
        y=max(0,i.min()-2*radius)
        x=max(0,j.min()-2*radius)
        window=rgb[y:i.max()+2*radius+1,x:j.max()+2*radius+1]
        areas.append((i-y,j-x))
        patches.append((gray(LINEAR_RGB[window]),radius))
    films=[]
    gains=opening(nex,tmp,patches)
    for gain,area,eye,ctrl,(_,q,b,_) in zip(gains,areas,eyes,controls,grids):
        # Locate the nearby lower lid in head coordinates. Never sample
        # another frame, outside the valid patch or from the other actor.
        patch=Patch(field,eye,rgb)
        rim,ok=patch.sample(q,np.clip(b+.75,1.68,2.65))
        films.append((np.tile(gain[area],4),ctrl[3:6],(rim/255)**2.2,ok))
    return films


def transmit(film,old,coat,target,hit,mask,q,b,eye,top,lower,gate,radius,shift=0.,*,lid=None):
    gain,view,rim,ok=film
    # Continue the reflected ray to a plane slightly above the cornea.
    # This is a local lid approximation. It clips the upper reflection
    # as the visible gap closes, with a penumbra near the opening.
    direction=2*hit[:,5:6]*hit[:,2:5]-view
    # Near the apex the wet surface already protrudes past most of the
    # rim. Its sag increases the distance a grazing ray must traverse.
    sag=np.maximum(0,.91-hit[:,4])
    dist=(.04+.80*sag)*radius/np.maximum(.18,direction[:,2])
    u=q+dist*direction[:,0]/eye[2]
    v=b+dist*direction[:,1]/eye[3]
    arch=np.maximum(0,1-u*u)/np.maximum(1e-5,1-q*q)
    # Test reflected rays at their exit coordinate, not at the
    # incident pixel. Only the parabolic part scales with arch.
    bottom=lower*arch if lid is None else (lower-lid.edge(q))*arch+lid.edge(u)
    exposed=smooth((v-top*arch+.06)/.17)*smooth((bottom-v+.06)/.17)
    exposed*=smooth(direction[:,2]/.23)*smooth((1-abs(u))/.20)
    # The transmission term changes the inherited signal only inside
    # the moving aperture. An occluded emitter must not reappear in it.
    iris=gate*mask
    weight=gate*(.10+.44*mask)*(.55+.45*hit[:,5]**2)
    # A second direction can leave a second pupil in the baked plate.
    # Recover the sclera inside the aperture in proportion to actual
    # iris travel, without shifting the surrounding skin or lids.
    weight+=shift*(gate-weight)*(.96+.04*mask)
    diffuse=old*(1-.79*iris*(1-gain))[:,None]
    mixed=diffuse+(target-diffuse)*weight[:,None]
    if lid is not None:
        mixed*=np.asarray(lid.shade(q,b,gate)).reshape(-1,1)
    mixed+=coat*(np.sqrt(gate)*exposed*(.54+.46*mask))[:,None]
    # A translated iris can leave a dark, cool arc on warm skin below
    # the synthetic lid. Blend only where the chroma and density support
    # that hypothesis. Keep creases and the inner corner.
    warmth=lambda rgb:(rgb[:,0]-rgb[:,1])/(gray(rgb)+.035)
    edge=smooth((b-lower+.045)/.27)*smooth((lower+.88-b)/.36)*smooth((.94-abs(q))/.38)
    cold=smooth((warmth(rim)-warmth(old)-.08)/.41)
    dark=smooth((gray(rim)-gray(old)+.02)/.10)
    restore=.82*edge*cold*dark*ok
    return mixed+(rim-mixed)*restore[:,None]
