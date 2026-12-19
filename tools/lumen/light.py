"""Illumination and detail in a moving material chart, independent of the analysis landmarks."""
import os
import subprocess
import tempfile

from chart import HERE,Path,np,cv2,require,smooth,eyes,full
from prism_surface import cornea,pigment,path_for,register
from material import key,digest,m,solve,boxes
from types import SimpleNamespace
from PIL import Image

Y=np.array([.299,.587,.114],dtype='f')


def gray(image):
    return image@Y


def blur(a,radius):
    return cv2.GaussianBlur(a,(0,0),radius)


def relief(image):
    # Keep the local scene exposure. Log compression prevents black pupils or
    # isolated specular highlights from dominating the detail band.
    y=gray(image.astype('f'))
    value=np.log(y+32.)
    return np.clip(value-blur(value,1.55),-.22,.22)


def sample(nex,root,base,chart,engine='run'):
    h,w,_=base.shape
    require(chart.shape==base.shape and engine in ('run','interpret'),'invalid projection')
    base.astype('<f4').tofile(root/'base.f32')
    chart.astype('<f4').tofile(root/'chart.f32')
    subprocess.run([nex,engine,HERE/'surface.nex',str(w),str(h),'512','512'],check=True,
                   cwd=root,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=35)
    result=np.fromfile(root/'mix.f32','<f4').reshape(h,w,3)
    require(np.isfinite(result).all(),'non-finite material')
    return result


def aperture(u,v,rig):
    lid=np.zeros_like(u)
    for x,y,r,h,t in rig['eyes']:
        a=(u-x)*np.cos(t)+(v-y)*np.sin(t)
        b=(v-y)*np.cos(t)-(u-x)*np.sin(t)
        lid=np.maximum(lid,smooth((1.32-np.hypot(a/r,b/(1.52*h)))/.46))
    return lid


def support(field,rig):
    u,v,x,y,gate,skin,shadow=field.transpose(2,0,1)
    left,right=rig['eyes']
    dx,dy=right[0]-left[0],right[1]-left[1]
    d=dx*dx+dy*dy
    p,q=u-.5*(left[0]+right[0]),v-.5*(left[1]+right[1])
    r=(dx*p+dy*q)/d
    t=(dx*q-dy*p)/d
    face=smooth((1.08-np.hypot(r,(t-.14)*.79))/.32)*smooth((skin-.14)/.69)
    mx,my,width,theta=rig['mouth']
    a=((u-mx)*np.cos(theta)+(v-my)*np.sin(theta))/width
    b=((v-my)*np.cos(theta)-(u-mx)*np.sin(theta))/width
    lips=smooth((np.hypot(a/1.10,b/.46)-1)/.43)
    stop=aperture(u,v,rig)
    hold=face*lips*(1-stop)*(1-gate)
    # The protected vermilion is smaller than the expression support.
    # Permit pigment-only repair around its contour, never inside it.
    boundary=smooth((np.hypot(a/.93,b/.31)-1)/.20)
    region=smooth((1.28-np.hypot(r,(t-.25)*.86))/.35)*smooth((skin-.03)/.46)
    return hold,face,stop,lips,region*boundary


def iris(rgb,field,rig,style,row,light,color):
    if row[11]>=.86:
        return 0
    coupled=row.copy()
    coupled[5:11]=row[44:50]
    aim=eyes(rig,style,coupled)
    rx,ry,sx,sy,power,diffuse=light
    u,v=field[...,0],field[...,1]
    count=0
    for (x,y,r,h,t),(ix,iy,radius),(az,el) in zip(rig['eyes'],style['eyes'],aim):
        i,j=np.nonzero((abs(u-x)<1.26*r)&(abs(v-y)<1.56*h))
        c,s=np.cos(t),np.sin(t)
        X,U=u[i,j],v[i,j]
        a=((X-x)*c+(U-y)*s)/r
        b=(U-y)*c-(X-x)*s
        edge=h*np.maximum(0,1-a*a)
        top=-edge*(1-.21*row[14]-1.85*row[11])
        bot=edge*(1-.55*row[14])
        view=smooth((b-top)/1.65)*smooth((bot-b)/1.8)*(1-smooth(row[11]/.86))
        dx,dy=1.14*r*np.sin(np.deg2rad([az,el]))
        px=(X-ix-c*dx+s*dy)/(radius*np.cos(np.deg2rad(az)))
        py=(U-iy-s*dx-c*dy)/(radius*np.cos(np.deg2rad(el)))
        rho=np.hypot(px,py)
        mask=view*smooth((1.13-rho)/.27)
        old=(np.clip(rgb[i,j],0,255)/255.)**2.2
        # Angle-dependent iris tint and a cool area light moving on the
        # cornea. Attenuate the original photographic highlight separately.
        ambient=1-.61*field[i,j,6]
        internal=smooth((rho-row[19]+.09)/.18)*smooth((1-rho)/.19)
        glint=np.exp(-.5*(((px+.63*dx/radius-rx)/sx)**2+((py+.63*dy/radius-ry)/sy)**2))
        spec=power*glint*ambient
        y0=gray(old)
        ramp=smooth((b-top)/3.)*smooth(.75+.53*py-.21*row[16]*px)
        strength=(.66*internal*ramp*(.035+diffuse))[:,None]*color
        steady=old*(1-.78*smooth((y0-.04)/.28))[:,None]
        target=.55*steady+.45*y0[:,None]*color+strength
        target=target*(.35+.65*internal[:,None])+spec[:,None]*[.79,.92,1.]
        mixed=old+mask[:,None]*(target-old)
        rgb[i,j]=255*np.maximum(mixed,0)**(1/2.2)
        count+=int((mask>.1).sum())
    return count


def tint_for(nex,chart):
    # A tint may only come from the matching registered generated material.
    # Do not borrow any geometry, expression or luminance from it.
    args=SimpleNamespace(nex=nex,backend=chart.identity['backend'])
    source=key(args,chart.spec['role'],chart.info)
    source['nex']=chart.identity['nex']
    folder=path_for(chart.cache,source)
    image,record=folder/'surface.png',folder/'surface.json'
    require(not folder.is_symlink() and not image.is_symlink(),'linked tint')
    doc=m.manifest(record)
    require(doc['identity']==source and doc['unet']==12 and doc['png']==digest(image),'different tint')
    register(chart.rig,solve(nex,image,boxes(image)))
    with Image.open(image) as photo:
        require(photo.size==(512,512) and photo.mode=='RGB','invalid tint image')
        rgb=np.asarray(photo,dtype='f')
    return rgb,digest(record)


class Material:
    def __init__(self,nex,chart,rows,tint=False):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.nex=nex
        self.chart=chart
        self.lights=cornea(nex,rows)
        self.rows=rows
        rgb=chart.image.astype('f')
        luma=gray(rgb)
        # Source-space detail and two opponent channels. Gradients and
        # pigment are sampled at the same point and with the same footprint.
        texture=np.stack([relief(rgb),blur(rgb[...,0]-luma,2.6),
                          blur(rgb[...,2]-luma,2.6)],axis=-1)
        texture.astype('<f4').tofile(self.root/'surface.f32')
        # Learn colour variation from an interior strip on the generated
        # material, not from a target RGB or the final shot. Only noisy
        # material triggers the extra cross-channel repair.
        left,right=np.asarray(chart.rig['eyes'])[:,:2]
        x,y=.5*(left+right)
        d=np.linalg.norm(right-left)
        yy,xx=np.ogrid[:512,:512]
        mask=(abs(xx-x)<.55*d)&(yy>y+.19*d)&(yy<y+.59*d)
        chroma=rgb-luma[...,None]
        residual=np.linalg.norm((chroma-blur(chroma,2.5))[mask],axis=-1)
        require(len(residual)>100,'insufficient material')
        self.noise=float(smooth((np.percentile(residual,90)-4)/6))
        self.median=np.median(chroma[mask],axis=0)
        self.tint=None
        if tint:
            neutral,self.tint=tint_for(nex,chart)
            colour=neutral-gray(neutral)[...,None]
            self.median=np.median(colour[mask],axis=0)
            self.tone=blur(colour,6.5)
        self.color=np.asarray(pigment(chart.rig['job']['prompt'],rgb,[e[:2] for e in chart.style['eyes']],chart.rig)['color'])**2.2

    def close(self):
        self.tmp.cleanup()

    def frame(self,source,k,coords=None):
        chart=self.chart
        row=self.rows[k]
        field=full(chart.sample(row) if coords is None else coords)
        hold,face,stop,lips,repair=support(field,chart.rig)
        goal=source.astype('f')
        lum=gray(goal)
        neutral=relief(goal)
        controls=np.stack([neutral,goal[...,0]-lum,goal[...,2]-lum],axis=-1)
        grid=np.stack([field[...,2],field[...,3],hold],axis=-1)
        region=cv2.boundingRect((hold>0).astype('uint8'))
        x,y,w,h=region
        require(w*h>0,'face outside camera')
        crop=np.s_[y:y+h,x:x+w]
        fresh=sample(self.nex,self.root,controls[crop],grid[crop])
        delta=fresh-controls[crop]
        # Restore a portion of lost skin detail while retaining local shading.
        change=.95*delta[...,0]*(lum[crop]+32.)
        if self.noise:
            # The fitted geometry is unchanged. Dampen excess source detail
            # on cheeks without transferring colour into the lips.
            change-=.33*self.noise*hold[crop]*fresh[...,0]*(lum[crop]+32.)
        goal[crop]+=change[...,None]
        # Only correct chroma where local outliers disagree with the material.
        red,blue=delta[...,1],delta[...,2]
        green=-(Y[0]*red+Y[2]*blue)/Y[1]
        lift=np.stack([red,green,blue],axis=-1)
        chroma=goal-gray(goal)[...,None]
        outlier=chroma-blur(chroma,3.4)
        risk=smooth((blur(np.linalg.norm(outlier,axis=-1),3.8)-6)/12)
        goal[crop]+=.22*lift
        goal-=(risk*face*lips*(1-stop)*.83)[...,None]*outlier
        if self.noise:
            # Estimate the illumination offset on the cheek under the
            # current light, excluding the iris and cast shadows.
            sample_mask=(hold>.91)&(field[...,6]<.26)
            if sample_mask.sum()>64:
                center=.72*np.median(chroma[sample_mask],axis=0)+.28*self.median
                raw=goal-gray(goal)[...,None]
                avg=blur(raw,7.5)
                # Chromatic drift receives a smooth limit. The jaw remains locked.
                pigment=center+7*np.tanh((avg-center)/13)
                if self.tint:
                    # Include the material around the moving corners of the
                    # lips. Gamut-limited pigment changes leave luminance alone.
                    x,y=field[...,2],field[...,3]
                    mx,my,r,t=chart.rig['mouth']
                    a=((x-mx)*np.cos(t)+(y-my)*np.sin(t))/r
                    b=((y-my)*np.cos(t)-(x-mx)*np.sin(t))/r
                    rim=smooth((1.44-np.hypot(a,1.7*b))/.35)
                    interior=smooth((np.hypot(a/.87,b/.24)-1)/.20)
                    repair=np.maximum(repair,rim*interior)
                    projected=cv2.remap(self.tone,x-.5,y-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                    pigment=.27*pigment+.73*projected
                mask=self.noise*repair*(1-stop)
                goal+=(.94*mask)[...,None]*(pigment-raw)
        eyes_px=iris(goal,field,chart.rig,chart.style,row,self.lights[k],self.color)
        require(np.isfinite(goal).all(),'invalid colour')
        pixels=np.rint(np.clip(goal,0,255)).astype('uint8')
        diff=(source!=pixels).any(axis=2)
        locked=(face*lips==0)&(stop==0)&(self.noise*repair==0)
        require(not diff[locked].any() and locked.any(),'protected area changed')
        return pixels,dict(changed_px=int(diff.sum()),protected_px=int(locked.sum()),iris_px=eyes_px)
