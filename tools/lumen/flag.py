"""Local negative fill and directional weave suppression in the moving head."""
import json
import subprocess
import tempfile
from pathlib import Path

from chart import HERE,cv2,full,np,require,smooth
from continuity import ENV,vector
from eyelid import local
from light import blur,gray


def schedule(nex,rows,amount,engine='run'):
    require(engine in ('run','interpret') and type(amount) is int and 1<=amount<=100,
            'invalid flag')
    track=np.column_stack((rows[:,[1,16,17,18]],np.full(len(rows),amount)))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'flag.json').write_text(json.dumps(track.tolist(),allow_nan=False))
        raw=subprocess.check_output([nex.resolve(),engine,HERE/'flag.nex'],env=ENV,cwd=tmp,timeout=30)
    out=np.array([vector(line,7) for line in raw.splitlines()],dtype='f')
    require(out.shape==(len(rows),7) and np.isfinite(out).all(),'invalid flag output')
    return out


def fringe(lum):
    # At three pixels per cycle a comb survives downsampling. Subtract
    # only the excess of horizontal high frequencies over vertical ones.
    hi=np.float32([-.125,-.25,.75,-.25,-.125])
    lo=np.float32([.08,.24,.36,.24,.08])
    h=cv2.sepFilter2D(lum,-1,hi,lo)
    v=cv2.sepFilter2D(lum,-1,lo,hi)
    x,y=(np.sqrt(np.maximum(0,blur(a*a,3))) for a in (h,v))
    return h*smooth((x-1.2)/2.1)*smooth((x/(y+.15)-1.15)/1.14)


def planes(chart,row):
    field=full(chart.sample(row))
    body=chart.body
    # This is the camera-space normal and longitude BEFORE blending
    # with the frontal texture. UV flattens at the occluding boundary.
    z=body.raster
    raster=np.fromfile(z.raster.root/'out.f32','<f4').reshape(*z.ids.shape,12)
    head=full(((z.ids>0)&(z.ids<=z.ends[0])).astype('f'))
    nx,ny,nz,phi=full(raster[...,6:10]).transpose(2,0,1)
    u,v=field[...,:2].transpose(2,0,1)
    mat=cv2.remap(body.matte[...,0],(u+body.offset-1)*.5,(v-1)*.5,cv2.INTER_LINEAR)
    # Taper over the mismatch between the latent portrait and the
    # polygon silhouette. A hard matte would draw a line down the ear.
    radius=abs(chart.rig['eyes'][1][0]-chart.rig['eyes'][0][0])
    coverage=blur(head,.192*radius)
    inside=smooth((coverage-.50)/.46)*smooth((head-.65)/.35)*smooth((mat-.32)/.49)
    for eye in chart.rig['eyes']:
        q,b=local(field,eye)
        inside*=smooth((np.maximum(abs(q),abs(b)*.42)-1.35)/.98)
    x,y,r,t=chart.rig['mouth']
    a,b=(u-x)/r,(v-y)/r
    inside*=smooth((np.hypot(a*np.cos(t)+b*np.sin(t),2*(b*np.cos(t)-a*np.sin(t)))-1.12)/.44)
    return inside,nx,ny,nz,phi


def expose(rgb,geometry,light):
    inside,nx,ny,nz,phi=geometry
    side,stops,lx,ly,lz,key,weight=light
    direct=np.maximum(0,nx*lx+ny*ly+nz*lz)
    extent=smooth((side*phi-.50)/.94)
    form=smooth((side*nx+.18)/.95)
    shade=extent*(.42+.58*form)*(1-key*direct)
    # Soften the projected edge, leave local reflectance detail intact.
    stop=inside*blur(stops*shade,8)
    img=rgb.astype('f')
    lum=gray(img)
    ripple=fringe(lum)*(1.00*weight*inside)
    diffuse=np.exp2(-stop[...,None]*np.float32([.43,.39,.30]))
    dst=(img-ripple[...,None])*diffuse
    require(np.isfinite(dst).all(),'non-finite negative fill')
    return np.clip(np.rint(dst),0,255).astype('uint8')


def revise(chart,row,light,rgb):
    if not light[6]:
        return rgb,0
    pixels=expose(rgb,planes(chart,row),light)
    return pixels,int((pixels!=rgb).any(-1).sum())
