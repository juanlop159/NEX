"""Use one corrected appearance for every view, with explicit fit and replay checks."""

import numpy as np
from material import (HERE,COST,Player,vector,parent,material,key,create,load_key,solve,boxes,
                      digest,content,require,m,w,smooth)
from prism_lids import blink
from projector import eyes
from nocturne import full


def register(rig,landmarks):
    # Coordinates are absolute points on the original 512px framing.
    raw,p,q,mouth=landmarks
    eyes0=np.asarray(rig['eyes'])[:,:2]
    span=np.linalg.norm(eyes0[1]-eyes0[0])
    expect=np.vstack((eyes0,rig['mouth'][:2]))
    found=np.vstack((np.array(raw[:4]).reshape(2,2),mouth[:2]))
    shift=np.linalg.norm(found-expect,axis=1)/span
    require(np.max(shift[:2])<=.065 and shift[2]<=.09,'correction changed face alignment')
    centers=[]
    for (x,y,r,h,_),(u,v,score) in zip(rig['eyes'],(p,q)):
        require(score>=1 and abs(u-x)<.58*r and abs(v-y)<1.18*h,'uncertain corrected iris')
        centers.append([float(x+np.clip(.82*(u-x),-.23*r,.23*r)),
                        float(y+np.clip(.44*(v-y),-.40*h,.40*h))])
    return dict(displacement=shift.tolist(),centers=centers)


def pigment(text,pixels,centers,rig):
    # Respect explicit direction. Otherwise measure the iris annulus,
    # excluding the centre, eyelids, and high-luminance points.
    for name,value in [('grey green eyes',[.47,.66,.56]),('green eyes',[.42,.63,.36]),
                       ('blue eyes',[.37,.55,.76]),('brown eyes',[.60,.39,.24])]:
        if name in text.lower():
            return dict(color=value,origin=name)
    yy,xx=np.ogrid[:512,:512]
    samples=[]
    for (x,y),(_,_,r,h,_) in zip(centers,rig['eyes']):
        d=np.hypot(xx-x,yy-y)/(.54*r)
        samples.append(pixels[(d>.50)&(d<.87)&(abs(yy-y)<.54*h)])
    values=np.concatenate(samples).astype('f')/255.
    values=values[(values.max(axis=1)<.73)&(values.min(axis=1)>.025)]
    require(len(values)>=8,'iris not measurable')
    col=np.median(values,axis=0)
    return dict(color=np.clip(.64*col/col.max(),.2,.78).tolist(),origin='annulus')


def combine(info,fields,z,mask,actor,lid):
    field,matte,closed,mouth=fields
    start=info['offset']
    strip=np.s_[:,start:start+64]
    locked=matte[strip][...,0]==1
    require(np.array_equal(field[strip][locked],actor[locked]),'portrait alignment changed')
    weight=mask*locked[...,None]
    support=w.pad(weight,start)
    delta=w.pad((z-actor)*weight,start)
    opened=field+delta
    changed=(lid!=z).any(axis=-1)
    require(not changed[~locked].any(),'blink outside locked actor')
    shut=opened+w.pad((lid-z)*weight,start)
    outside=support[...,0]==0
    require(np.array_equal(opened[outside],field[outside]) and
            np.array_equal(shut[outside],field[outside]) and np.isfinite(opened).all()
            and (opened!=field).any(),'invalid material support')
    return (opened,matte,shut,mouth),dict(locked=int(outside.sum()),mask=w.fingerprint(support),
             opened=w.fingerprint(opened),shut=w.fingerprint(shut))


def path_for(cache,source):
    return cache/('prism-'+content(source)[:24])


def correct(a,spec,assets,allowed):
    mesh,fields,endpoint,side,mask=assets
    info=mesh.info
    role=spec['role']
    stage,actor=parent(a.cache,role,info)
    source=key(a,role,info)
    dest=path_for(a.cache,source)
    require(not dest.is_symlink(),'linked material')
    cold=not dest.exists()
    if cold:
        require(not a.resume and allowed>=COST,'missing material or insufficient steps')
        create(a,role,stage,info,source,dest)
    meta=dest/'surface.json'
    doc=m.manifest(meta)
    photo=dest/'surface.png'
    require(doc['identity']==source and doc['unet']==COST and not photo.is_symlink()
            and doc['png']==digest(photo),'changed surface')
    z=load_key(dest,dict(file='surface.f32',sha256=doc['sha256']))[0]
    rig=info['fit']['rig']
    _,support=material(a.nex,stage,rig)
    landmarks=solve(a.nex,photo,boxes(photo))
    registration=register(rig,landmarks)
    from PIL import Image
    with Image.open(photo) as im:
        color=pigment(role['text'],np.asarray(im),registration['centers'],rig)
    used=COST if cold else 0
    lid,proof_lid,count=blink(a,info,digest(meta),z,allowed-used)
    fixed,proof=combine(info,fields,z,support,actor,lid)
    calibration=dict(parent=source['actor'],material=digest(meta),fit=registration,
                     iris=color,latent=proof,eyelid=proof_lid)
    return (mesh,fixed,endpoint,side,mask),calibration,used+count


def cornea(nex,rows,engine='run'):
    import json
    import subprocess
    import tempfile
    from pathlib import Path
    from volume import ENV
    require(engine in ('run','interpret') and len(rows)<=280,'invalid eye path')
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder)/'eye.json').write_text(json.dumps(rows[:,[1,16,17,18,19]].tolist(),allow_nan=False))
        raw=subprocess.check_output([nex.resolve(),engine,HERE/'cornea.nex'],env=ENV,
                                    cwd=folder,timeout=20)
    values=np.stack([vector(line,6) for line in raw.splitlines()])
    require(values.shape==(len(rows),6) and np.isfinite(values).all(),'invalid cornea')
    return values


class Portrait(Player):
    def __init__(self,nex,assets,prepare,calibration,rows):
        super().__init__(nex,*assets,prepare)
        self.reflection={r.tobytes():v for r,v in zip(rows,cornea(nex,rows))}
        self.style['eyes']=[[*center,old[2]] for center,old in
            zip(calibration['fit']['centers'],self.style['eyes'])]
        self.style['pigment']=[*calibration['iris']['color'],.42]

    def draw(self,row,mode,tail):
        pixels,stats=super().draw(row,mode,tail)
        if row[11]>=.86:
            return pixels,stats
        # Reduce baked-in cold reflections on the *moving* iris.
        # Preserve the travelling lamp lobe and never shade beyond the sclera.
        rays=row.copy()
        rays[5:11]=row[44:50]
        angles=eyes(self.rig,self.style,rays)
        lookup=full(self.mesh.uv)
        rx,ry,sx,sy,intensity,diffuse=self.reflection[row.tobytes()]
        key=np.array([row[16],row[17],.87])
        key/=np.linalg.norm(key)
        half=key+[0.,0.,1.]
        half/=np.linalg.norm(half)
        for eye,center,aim in zip(self.rig['eyes'],self.style['eyes'],angles):
            x,y,r,h,t=eye
            i,j=np.nonzero((abs(lookup[...,0]-x)<1.15*r)&(abs(lookup[...,1]-y)<1.55*h))
            X,Y=lookup[i,j].T
            c,s=np.cos(t),np.sin(t)
            az,el=np.deg2rad(aim)
            du,dv=1.14*r*np.sin([az,el])
            dx,dy=c*du-s*dv,s*du+c*dv
            ix,iy,radius=center
            u=((X-x)*c+(Y-y)*s)/r
            v=(Y-y)*c-(X-x)*s
            opening=h*np.maximum(0,1-u*u)
            upper=-opening*(1-.21*row[14]-1.85*row[11])
            lower=opening*(1-.55*row[14])
            vis=smooth((v-upper)/1.75)*smooth((lower-v)/1.9)*(1-smooth(row[11]/.86))
            a=(X-ix-dx)/(radius*np.cos(az))
            b=(Y-iy-dy)/(radius*np.cos(el))
            rho=np.hypot(a,b)
            catch=np.hypot((X-ix-.36*dx)/radius-1.43*half[0],
                           (Y-iy-.36*dy)/radius-1.43*half[1])
            rgb=(pixels[i,j].astype('f')/255.)**2.2
            light=rgb@np.array([.21,.72,.07],dtype='f')
            color=np.array(self.style['pigment'][:3])**2.2
            chroma=color/(color@[.21,.72,.07])
            density=smooth((1.01-rho)/.16)*smooth((catch-.095)/.14)*vis
            body=light/(1+light/.070)
            iris=body[:,None]*(.25+.75*chroma)
            iris*=1-.83*smooth((row[19]+.08-rho)/.17)[:,None]
            rgb+=density[:,None]*.82*(iris-rgb)
            # Radial strands turn with each eye. The pupil and limbal ring
            # mask the scattering bed, and the upper lid casts a soft shadow.
            phi=np.arctan2(b,a)
            band=smooth((rho-row[19]+.05)/.16)*smooth((.98-rho)/.17)
            strands=1+.14*np.sin(17*phi+3*rho)+.11*np.sin(29*phi-5*rho)
            gain=(.24+.76*smooth(.45+.55*b-key[0]*a*.34))
            rgb+=(density*band*strands*gain*diffuse)[:,None]*color
            A=((X-ix-.42*dx)/radius-rx)/sx
            B=((Y-iy-.42*dy)/radius-ry)/sy
            spot=np.exp(-.5*(A*A+B*B))+.06*np.exp(-.055*(A*A+B*B))
            rgb+=(intensity*spot*vis*smooth((1.1-rho)/.21))[:,None]*[.84,.91,1.]
            pixels[i,j]=np.rint(255*np.clip(rgb,0,1)**(1/2.2)).astype('uint8')
        return pixels,stats
