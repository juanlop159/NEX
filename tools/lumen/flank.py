"""Reproject the verified neural side of the actor onto the visible head."""
import subprocess

from chart import HERE,Image,cv2,full,m,np,orbit,require,smooth
from continuity import ENV
from eyelid import local
from finish import validate
from light import blur
from surface_detail import footprint


def plate(cache,specs,role,identity):
    from chart import content
    side=orbit.keypath(cache,*specs[role])
    record=m.manifest(side/'side.json')
    require(not side.is_symlink() and not (side/'side.json').is_symlink() and
            content(record)==identity['inputs'][role],'wrong side view')
    return validate(side/'side.png',record['png']),record['png']


def chart_uv(chart,row):
    field=full(chart.sample(row))
    body=chart.body
    z=body.raster
    # Use camera visibility before the soft blend into the frontal UV.
    raster=np.fromfile(z.raster.root/'out.f32','<f4').reshape(*z.ids.shape,12)
    head=((z.ids>0)&(z.ids<=z.ends[0])).astype('f')
    cover=full(head)
    values=full(raster[...,[4,5,8,9]]*head[...,None])
    x,y,nz,phi=(values/np.maximum(cover,.001)[...,None]).transpose(2,0,1)
    u,v=body.mesh.local(x,y)
    sign=-np.sign(chart.endpoint)
    matte=cv2.remap(body.matte[...,0],(field[...,0]+body.offset-1)*.5,
                    (field[...,1]-1)*.5,cv2.INTER_LINEAR)
    # This plate is reliable behind the outer eye and above the neck.
    flank=smooth((sign*u-.38)/.33)*smooth((1.24-sign*u)/.13)
    flank*=smooth((v+1.31)/.44)*smooth((1.13-v)/.35)
    flank*=smooth((sign*phi-.82)/.34)
    # Reject folds, back-facing triangles and unstable grazing samples.
    det,major,minor=footprint(x,y)
    trust=smooth((minor-.25)/.46)*smooth((2.1-major)/.59)*(det>0)
    visible=smooth((blur(cover,4)-.53)/.46)*smooth((nz-.05)/.34)
    opacity=visible*trust*smooth((matte-.20)/.46)*flank
    for eye in chart.rig['eyes']:
        a,b=local(field,eye)
        opacity*=smooth((np.maximum(abs(a),abs(b)*.42)-1.36)/.65)
    mx,my,r,t=chart.rig['mouth']
    a,b=(field[...,0]-mx)/r,(field[...,1]-my)/r
    opacity*=smooth((np.hypot(a*np.cos(t)+b*np.sin(t),2*(b*np.cos(t)-a*np.sin(t)))-1.14)/.46)
    opacity*=cover==1
    return x,y,opacity


def transfer(nex,tmp,rgb,tex,coords,sigma,mode='run'):
    x,y,opacity=coords
    u,v,r,s=cv2.boundingRect((opacity>0).astype('uint8'))
    if r*s==0:
        return rgb
    zone=np.s_[v:v+s,u:u+r]
    valid=opacity>0
    # Crop the atlas, leaving room for the footprint of the sampler.
    x0=max(0,int(x[valid].min())-6)
    y0=max(0,int(y[valid].min())-6)
    region=tex[y0:int(y[valid].max())+7,x0:int(x[valid].max())+7]
    th,tw=region.shape[:2]
    uv=np.stack((x[zone]-x0,y[zone]-y0,opacity[zone]),-1)
    rgb[zone].astype('<f4').tofile(tmp/'base.f32')
    region.astype('<f4').tofile(tmp/'surface.f32')
    uv.astype('<f4').tofile(tmp/'chart.f32')
    subprocess.run([nex,mode,HERE/'regrain.nex',str(r),str(s),str(tw),str(th),str(sigma)],
                   cwd=tmp,env=ENV,check=True,timeout=60)
    out=np.fromfile(tmp/'mix.f32','<f4').reshape(s,r,3)
    require(np.isfinite(out).all() and np.min(out)>=0 and np.max(out)<=255,'invalid detail transfer')
    result=rgb.copy()
    result[zone]=np.rint(out).astype('uint8')
    return result


class Flank:
    def __init__(self,nex,tmp,path,sha,level):
        self.nex,self.tmp,self.level=nex,tmp,level
        with Image.open(validate(path,sha),formats=['PNG']) as img:
            require(img.mode=='RGB' and img.size==(768,512) and img.n_frames==1,'invalid side photo')
            self.tex=np.asarray(img)

    def frame(self,chart,row,rgb):
        if abs(row[1])<=10:
            return rgb,0
        x,y,matte=chart_uv(chart,row)
        amount=.91*self.level/100*smooth((abs(row[1])-10)/20)
        # Radius is in screen pixels. Link it to projected eye separation
        # so a camera push does not change which detail is considered local.
        radius=float(np.clip(chart.body.mesh.scale*row[21]*.078,2,12))
        coords=x,y,(matte*amount).astype('f')
        output=transfer(self.nex,self.tmp,rgb,self.tex,coords,radius)
        return output,int((output!=rgb).any(-1).sum())
