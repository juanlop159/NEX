"""Reproject a verified night into a wide camera without another model pass."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from performance import (identity,compile_take,fingerprint,rigged_head,shower,expose,full,
                         matte,vector,digest,require,manifest,rgb8)
from backdrop import Backdrop,layered
from registration import register
from transport import trajectory

PROGRAM=Path(__file__).with_name('panorama.nex')
W,H=896,504


def solve(exe,inputs,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'view.json').write_text(json.dumps(inputs,allow_nan=False))
        raw=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=40,
                                    env=dict(os.environ,NEX_NO_UPDATE='1'))
    v=vector(raw.strip(),8)
    x,span,left,top=map(int,v[:4])
    require(v[7]>-1e8,'no safe camera for this silhouette')
    require(list(v[:4])==[x,span,left,top] and x in (-64,-32,0,384,416,448)
            and span in range(512,897,64) and left==(896-span if x<=0 else 0)
            and top in (0,(span-H)//2,span-H) and np.all((v[4:6]>=0)&(v[4:6]<=1.000001)),
            'invalid camera')
    return dict(x=x,span=span,left=left,top=top,contrast=float(v[4]),
                target=float(v[5]) if inputs[3][2] else None)


def grid(data):
    return np.rint(data.reshape(16,32,16,32).mean((1,3))).astype(int).ravel().tolist()


def edge_map(background):
    p=background**(1/2.2)
    dx=np.diff(p,axis=1,append=p[:,-1:])
    dy=np.diff(p,axis=0,append=p[-1:])
    return np.maximum(np.abs(dx),np.abs(dy)).mean(2)


def attention(plate,night):
    # A small coloured lamp against a darker field can matter more than
    # a whole bank of high-frequency wave crests. Give one compact light
    # a limited vote. It is not an object detector.
    with Image.open(night/'assets/scene/scene.png',formats=['PNG']) as im:
        raw=np.asarray(im,dtype='f')/255
    high=raw.max(2)
    local=high-cv2.GaussianBlur(high,(0,0),18)
    glow=np.maximum(high-.57,0)*np.maximum(local,0)*np.ptp(raw,axis=2)
    heat=cv2.GaussianBlur(glow,(0,0),10)
    y,x=np.unravel_index(heat.argmax(),heat.shape)
    yy,xx=np.mgrid[16:512:32,16:512:32]
    group=np.exp(-((xx-x)**2+(yy-y)**2)/(2*32**2)).ravel()
    cells=glow.reshape(16,32,16,32).mean((1,3))
    weight=float(heat.max())*float(cells.max()/max(.001,cells.sum()))
    edges=np.array(grid(edge_map(plate)*32768))
    boost=edges.sum()*min(.5,90*weight)*group/group.sum()
    return np.minimum(65535,edges+boost).astype(int).tolist()


def regular(path,signature=None):
    require(path.is_file() and not path.is_symlink(),'missing or linked '+path.name)
    if signature is not None:
        require(digest(path)==signature,'different '+path.name)
    return path


class View:
    def __init__(self,nex,night,take,focus,stills=None):
        self.night,self.take=night,take
        self.exe=nex
        self.source=digest(regular(night/'result.json'))
        self.movie=digest(regular(take/'result.json'))
        meta,stages,face,alignment,scene,target=identity(SimpleNamespace(nex=nex,source=night))
        require(layered(meta.get('contour')),'requires a measured --contorno night')
        self.doc=doc=manifest(take/'result.json')
        require(doc['version']=='nex-directed/1' and doc['preview'] is (stills is not None) and doc['reflections']
                and doc['eyelid'] and doc['volume'] and doc['iris']
                and doc['source']==self.source and doc['parent']==meta['parent']
                and doc['stages']==stages and doc['programs']==fingerprint(nex)
                and doc['backend']==target[-1] and doc['alignment']==alignment
                and all(doc[k]==meta[k] for k in ('side','rain')),'expected a matching --cine film')
        plan,timing,rows,signals,cue=compile_take(nex,doc['plan']['line'],meta['side'],meta['seed'],meta['rain'])
        self.n=plan['frames']
        regular(take/'cue.json',doc['cue'])
        require(plan==doc['plan'] and timing==doc['timing'] and cue==manifest(take/'cue.json')
                and self.n in (160,280),'different direction')
        if stills is None:
            indices=list(range(self.n))
            self.original=regular(take/'film.mp4',doc['exports']['film.mp4'])
            for stem in ('resonance','accent','air','music'):
                regular(take/(stem+'.wav'),doc['audio']['stems'][stem])
        else:
            require(1<=len(stills)<=16 and len(set(stills))==len(stills)
                    and all(type(k) is int and 0<=k<self.n for k in stills)
                    and doc['exports'] is None and doc['audio'] is None
                    and not (take/'film.mp4').exists(),'invalid still set')
            indices=stills
            self.original=None
        require(len(doc['frames'])==len(indices),'different direction')
        self.records=dict(zip(indices,doc['frames'],strict=True))
        actor=night/'assets/actor/subject.png'
        optical,pigment,eyes=register(nex,actor,target[2],face['style'],alignment)
        from gesture import Gesture,enabled
        self.optical=optical
        self.acting=Gesture(nex,timing,actor,optical,pigment,rows) if enabled(plan['line']) else None
        expected=self.acting.info if self.acting else None
        self.poses=np.asarray(self.acting.gazes) if self.acting else rows[:-1]
        self.contact=self.finish=None
        require(doc.get('gesture')==expected,'different expression controls')
        if 'matiz' in doc or (take/'matiz').exists() or (take/'matiz').is_symlink():
            from contact import Contact
            require(expected and 'matiz' in doc,'missing mouth key or direction')
            self.contact=Contact(nex,take/'matiz',actor.parent,face,timing)
            require(self.contact.info==doc['matiz'],
                    'different mouth key or direction')
        require(doc['iris']==eyes,'different eyes')
        self.eyes=eyes['apertures']
        self.plate=Backdrop(night/'assets',face['rig'],meta['contour'])
        head,protect=rigged_head(target[2],matte(nex,scene))
        self.model,self.motion=trajectory(nex,head,protect,actor,signals[:,4],
                                          self.plate.alpha if 'cascade' in doc['volume'] else None)
        self.fiber=None
        self.clock=None
        self.platform=None
        self.stage=None
        self.ambient=None
        self.journey=None
        self.contour=meta['contour']
        self.lids=rows[:-1,8].tolist()
        self.cloth=None
        self.protect=protect
        self.signals=signals[:-1]
        self.turns=self.signals[:,4]
        checked=self.model.audit(self.turns,self.motion)
        self.maps=doc['volume']['maps']
        require(dict(checked,maps=self.maps)==doc['volume'] and set(self.maps)==set(map(str,indices))
                and checked['minimum']==doc['minimum_step'],'different trajectories')
        for k,f in self.records.items():
            require(f['tick']==k and f['controls']==rows[k].tolist() and
                    f['signal']==signals[k].tolist(),'different frame controls')
        self.rain=shower(nex,self.n,.36) if meta['rain'] else None
        # Include neutral, turn extremes and maxima of all inertia modes.
        ticks={0,int(self.turns.argmin()),int(self.turns.argmax())}
        for u in self.motion.T:
            ticks.update((int(u.argmin()),int(u.argmax())))
        # The camera needs the full motion envelope even for one still.
        # Missing stills only contribute freshly projected geometry here.
        cover=np.maximum.reduce([self.mask(k) if k in self.records else
                                 self._coverage(self.model.project(self.turns[k],self.motion[k])[0])
                                 for k in sorted(ticks)])
        center=sum(q[0] for q in face['rig']['eyes'])/2
        self.inputs=[grid(cover*255),attention(self.plate.background,night),center,focus]
        self.camera=solve(nex,self.inputs)
        self.correction=None
        if not focus[2]:
            # A local highlight can make the solver clip a more important
            # part of the scene. Check the measured turn envelope before
            # rendering. Retry once with a full-plate request if needed.
            def inspect(camera):
                test=Visibility(self.plate.background,camera,focus)
                actor=np.zeros((H,W),'f')
                x=camera['x']
                actor[:,max(0,x):min(x+512,W)]=cover[:H,max(0,-x):min(512,W-x)]
                report=test.compare(cover,actor)
                return [report[side]['contrast'] for side in ('before','after')]
            before,after=inspect(self.camera)
            if before is not None and after<before:
                other=solve(nex,[*self.inputs[:3],[256,256,360]])
                _,revised=inspect(other)
                self.correction=dict(before=before,first=after,retry=revised,accepted=revised>after)
                if revised>after:
                    self.camera=other

    def mask(self,k):
        uv,_,step=self.model.project(self.turns[k],self.motion[k])
        require(hashlib.sha256(uv.tobytes()).hexdigest()==self.maps[str(k)]
                and self.records[k]['step']==step,'different head projection')
        return self._coverage(uv)

    def _coverage(self,uv):
        lookup=full(uv)
        a=cv2.remap(self.plate.alpha,lookup-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # Test the projected support used by the iris shader, not a fixed
        # window in screen space which can intersect the temple in a turn.
        for x,y,w,h,*_ in self.eyes:
            zone=(np.abs(lookup[...,0]-x)<1.35*w)&(np.abs(lookup[...,1]-y)<1.25*h)
            require(zone.any() and a[zone].min()==1,'unprotected projected eye')
        return a

    def frame(self,k):
        record=self.records[k]
        path=regular(self.take/f'frame_{k:03d}.png',record['sha256'])
        with Image.open(path,formats=['PNG']) as im:
            require(im.mode=='RGB' and im.size==(512,512),'invalid square PNG')
            return np.asarray(im)


def field(plate,camera):
    # Preserve a single scale on both axes. Continue out-of-field light
    # behind the subject by diffusing the edge of the plate, never tiling.
    span=camera['span']
    left,top=camera['left'],camera['top']
    scene=cv2.resize(plate,(span,span),interpolation=cv2.INTER_LINEAR)[top:top+H]
    right=W-left-span
    # Continue the border column along image tangents. Defocus across
    # the tangent slowly, or a row of seats will end in a vertical line.
    canvas=cv2.copyMakeBorder(scene,0,0,left,right,cv2.BORDER_REPLICATE)
    if span<W:
        source=scene[:,::-1] if left else scene
        target=canvas[:,::-1] if left else canvas
        band=source[:,-48:]
        value=band.mean(2)
        dy,dx=np.gradient(value)
        def blur(x):
            return cv2.GaussianBlur(x,(0,0),4)
        numerator=blur(dx*dy)[:,-18:].mean(1)
        denom=blur(dy**2)[:,-18:].mean(1)
        slope=np.clip(numerator/(denom+2e-5),-.65,.65)
        r=np.arange(H,dtype='f')
        v,u=np.mgrid[0:H,1:W-span+1].astype('f')
        advance=24*(1-np.exp(-u/24))
        # Limit compression to a monotone scan in the border flow.
        bend=cv2.GaussianBlur(slope[:,None],(1,81),14)[:,0]*24
        tangent=np.maximum.accumulate(r*.6+bend)-r*.6
        yy=v+advance*(tangent[:,None]/24)
        xx=47-4*(1-np.exp(-u/24))
        echo=cv2.remap(band,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        blurrier=cv2.GaussianBlur(echo,(0,0),2.8)
        shadow=1-.26*np.sin(u*np.pi/(2*(W-span)))
        target[:,span:]=(echo+(blurrier-echo)*np.minimum(1,u/72)[...,None])*shadow[...,None]
    # Retain highlight hue on luminous objects. Roll off a broad white
    # studio background rather than interpreting it as a light source.
    gray=canvas.mean(axis=2,keepdims=True)
    canvas/=1+2.85*gray
    return canvas


def hem(linear,support,back,at_left):
    # Only continue a clipped lower garment. The measured length left in
    # frame controls the fall of its tangent. No face or hair synthesis.
    start=0 if at_left else 511
    edge=support[:H,start]
    require(edge[:352].max()<.08,'clipped upper silhouette on inner side')
    cut=np.flatnonzero(edge>.10)
    if not len(cut):
        return None
    y0=int(cut[0])
    length=H-y0
    depth=min(112,length+8)
    sx=1 if at_left else -1
    y,x=np.mgrid[:H,:depth].astype('f')
    v=y-(x+1)*(length/depth)*(.76+.49*(x+1)/depth)
    u=start+sx*.28*x
    coords=np.stack([u,v],axis=-1)
    def warp(img):
        return cv2.remap(img,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    a=warp(support)*np.clip((depth-1-x)/6,0,1)
    a[:y0]=0
    contribution=warp(linear-back*(1-support[...,None]))
    rgb=contribution*np.clip((depth-1-x)/6,0,1)[...,None]
    rgb[a==0]=0
    return a,rgb


def secondary_rain(nex,n):
    program=PROGRAM.parents[1]/'soundstage/rain.nex'
    raw=subprocess.check_output([nex,'run',program,str(n),'20','7259','0.36'],timeout=45)
    return np.stack([vector(line,980) for line in raw.splitlines()]).astype('f').reshape(n,196,5)


def crown(path):
    """Top-connected, bright low-texture studio light. No skin recolouring."""
    with Image.open(path,formats=['PNG']) as im:
        gray=np.asarray(im.convert('L'),dtype='f')
    y=np.arange(512,dtype='f')[:,None]
    def ramp(x):
        t=np.clip(x,0,1)
        return t*t*(3-2*t)
    detail=cv2.blur(np.abs(gray-cv2.GaussianBlur(gray,(0,0),1.75)),(5,5))
    # Stop at the first textured or dark strand down each column.
    bank=ramp((4-detail)/3)*ramp((gray-112)/66)*ramp((55-y)/16)
    return np.minimum.accumulate(bank,axis=0)


class Lens:
    def __init__(self,view,border=False):
        self.trim=None
        if border:
            require(all(y-2*h>56 for _,y,_,h,_ in view.eyes),'unsafe crown crop')
            self.trim=crown(view.night/'assets/actor/subject.png')
        self.view=view
        self.camera=view.camera
        self.x=self.camera['x']
        self.base=field(view.plate.background,self.camera)
        self.audit=Visibility(view.plate.background,self.camera,view.inputs[3])
        self.square=slice(max(0,-self.x),min(512,W-self.x))
        self.region=slice(max(0,self.x),min(self.x+512,W))
        self.rain=secondary_rain(view.exe,view.n) if view.rain is not None else None
        self.linear=(np.arange(256,dtype='f')/255)**2.2

    def background(self,k):
        view=self.view
        other=view.journey.frame(k) if view.journey is not None else None
        if other is not None:
            base,audit=other
        else:
            base,audit=self.base,self.audit
            if view.clock is not None:
                base=view.clock.paint(base,k)
            if view.stage is not None:
                base=view.stage.paint(k)
            if view.platform is not None:
                base=view.platform.paint(base,k)
        return base,audit

    def expose(self,k):
        view=self.view
        old=view.frame(k)
        actor=self.linear[old]
        a=view.mask(k)
        base,audit=self.background(k)
        if view.ambient is not None:
            rain=0
            if self.rain is not None:
                rain=np.zeros_like(actor)
                expose(rain,view.rain[k],float(view.signals[k,2]),a)
            actor,old=view.ambient.illuminate(view,k,actor,a,rain,base)
        canvas=base.copy()
        layer=np.zeros((H,W),'f')
        layer[:,self.region]=a[:H,self.square]
        left=self.x>0
        extra=hem(actor,a,view.plate.background,left)
        if extra is not None:
            cover,rgb=extra
            edge=slice(self.x-cover.shape[1],self.x) if left else slice(self.x+512,self.x+512+cover.shape[1])
            if left:
                cover,rgb=cover[:,::-1],rgb[:,::-1]
            layer[:,edge]=cover
            canvas[:,edge]=rgb+canvas[:,edge]*(1-cover[...,None])
        if self.rain is not None:
            side=slice(0,self.x) if left else slice(self.x+512,W)
            expose(canvas[:,side],self.rain[k],float(view.signals[k,2]),layer[:,side])
        # The PNG is already premultiplied over the original night with
        # its weather exposed. Exchange only the transmitted background.
        delta=base[:,self.region]-view.plate.background[:H,self.square]
        area=layer[:,self.region,None]
        mixed=actor[:H,self.square]+delta*(1-area)
        # Do not amplify 8-bit rounding noise when a bright background
        # becomes dark. At zero coverage use the new plate with the same
        # deterministic shutter samples, interpolating only at the fringe.
        if self.rain is not None:
            if view.ambient is not None:
                weather=rain
            else:
                weather=np.zeros_like(actor)
                expose(weather,view.rain[k],float(view.signals[k,2]),a)
            canvas[:,self.region]+=weather[:H,self.square]
        dest=canvas[:,self.region]
        dest+=(mixed-dest)*np.minimum(1,area*8)
        opaque=area[:,:,0]==1
        dest[opaque]=actor[:H,self.square][opaque]
        out=rgb8(np.maximum(canvas,0)**(1/2.2))
        require(np.array_equal(out[:,self.region][opaque],old[:H,self.square][opaque]),'changed opaque actor')
        if view.fiber is not None:
            from fiber import transmit
            uv,_,_=view.model.project(view.turns[k],view.motion[k])
            lookup=full(uv)[:H,self.square]
            field=cv2.remap(view.fiber,lookup-.5,None,cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
            rain=0 if self.rain is None else weather[:H,self.square]
            active=transmit(dest,base[:,self.region],area[:,:,0],field,rain)
            require(int(active.sum())<=H*W//20,'uncertain projected hair support')
            if self.rain is not None and active.any():
                # Foreground rain is unchanged. Rear drops become visible
                # through the newly transparent area of the strands.
                revised=a.copy()
                revised[:H,self.square]=area[:,:,0]
                delta=np.zeros_like(actor)
                expose(delta,view.rain[k],float(view.signals[k,2]),revised)
                dest[active]+=(delta[:H,self.square]-rain)[active]
            out[:,self.region][active]=rgb8(np.maximum(dest[active],0)**(1/2.2))
        if self.trim is not None:
            uv,_,_=view.model.project(view.turns[k],view.motion[k])
            spill=cv2.remap(self.trim,full(uv[:29])[:56]-.5,None,cv2.INTER_LINEAR)
            band=out[:56,self.region]
            m=spill[:,self.square,None]*area[:56]
            sky=base[:56,self.region].copy()
            if self.rain is not None:
                sky+=weather[:56,self.square]
            band[:]=rgb8((self.linear[band]*(1-m)+sky*m)**(1/2.2))
            layer[:56,self.region]*=1-m[...,0]
        if view.cloth is not None:
            active,coverage=view.cloth.apply(view,k,dest,a,self.square)
            layer[:,self.region][active]=coverage[active]
            out[:,self.region][active]=rgb8(np.maximum(dest[active],0)**(1/2.2))
        if view.finish is not None:
            view.finish.apply(view,k,out[:,self.region],layer[:,self.region],field,base[:,self.region],lookup)
        return out,audit.compare(a,layer)

class Visibility:
    """Sample what remains of the *source* plate. Synthetic spill scores zero."""
    def __init__(self,background,camera,focus):
        rgb=np.rint((background**(1/2.2)).reshape(64,8,64,8,3).mean((1,3))*255)
        self.edges=[np.abs(np.diff(rgb,axis=i)).sum(2) for i in (0,1)]
        self.total=sum(float(q.sum()) for q in self.edges)
        self.camera=camera
        y,x=np.mgrid[0:512,0:512].astype('f')+.5
        self.x=x*camera['span']/512+camera['left']
        self.y=y*camera['span']/512-camera['top']
        self.coords=np.stack((self.x-.5,self.y-.5),axis=-1)
        self.visible=(self.y>=0)&(self.y<H)&(self.x>=0)&(self.x<W)
        u,v,r=focus
        self.focus=((x-u)**2+(y-v)**2<=r*r) if r else None

    def measure(self,t):
        tile=t.reshape(64,8,64,8).mean((1,3))
        seen=sum(float((e*np.minimum(m[1:],m[:-1])).sum())
                 for m,e in zip((tile,tile.T),[self.edges[0],self.edges[1].T],strict=True))
        return dict(area=round(float(t.mean()),6),contrast=round(seen/self.total,6) if self.total else None,
                    focus=round(float(t[self.focus].mean()),6) if self.focus is not None else None)

    def compare(self,a,layer):
        free=cv2.remap(1-layer,self.coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return dict(before=self.measure(1-a),after=self.measure(free*self.visible))
