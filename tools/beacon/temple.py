"""Rebuild the exposed temple of one actor. Eight explicit local U-Net steps."""
import argparse
from pathlib import Path
import math
import os
import shutil
import tempfile
from PIL import Image
import time

import numpy as np

from engine import (CAST,HERE,compile_take,content,digest,identity,m,orbit,require)
from lighting import Actor,Player,Torso,smooth
from relief import sample
from mesh import w,interpolate
from worker import parse_job


def profile(mesh,matte,sign):
    # Sample along face-local rows. The first edge after the eye matters,
    # not the last opaque object in the scene. Leave room for the spatial
    # support of the decoder. Work on both left and right turns.
    import cv2
    u=np.arange(72,166,dtype='f')*.01
    v=np.arange(-160,201,dtype='f')*.01
    x,y=mesh.screen(-sign*u[None,:],v[:,None])
    opacity=sample(matte,x,y)[...,0]
    last=(opacity>=.67).cumprod(axis=1).sum(axis=1)
    radius=np.maximum(.755,.72+last*.01-.095)
    return v,cv2.GaussianBlur(radius[:,None],(1,0),6)[:,0]


class Shell(Torso):
    def rays(self,x,y,yaw,endpoint):
        X,Y,A,B,hidden,normal,skin,phi,gain=super().rays(x,y,yaw,endpoint)
        sign=np.sign(endpoint)
        if not hasattr(self,'limit'):
            self.limit=profile(self.mesh,self.matte,sign)
        u,v=self.local(X,Y)
        du,dv=self.local(x,y)
        q=-sign*u
        # A monotone transition joins the frontal map without reflecting
        # the eye corner or sampling a boat from beyond the head.
        start=.73
        width=np.interp(v,*self.limit)-start
        safe=start+width*np.tanh(np.maximum(0,q-start)/width)
        face=-sign*du
        gate=smooth((q-.655)/.09)*smooth((1.13-face)/.27)
        gate*=smooth((dv+1.46)/.44)*smooth((self.lip+.56-dv)/.43)
        gate*=smooth(abs(yaw/endpoint))
        shift=sign*np.maximum(0,q-safe)*gate
        before=sample(self.matte,X,Y)[...,0]
        X=(X+self.mesh.c*self.mesh.scale*shift).astype('f')
        Y=(Y+self.mesh.s*self.mesh.scale*shift).astype('f')
        self.uv=np.stack((X-self.offset,Y),axis=2).astype('f')
        # Give the resampled side preference where the old UV was unreliable.
        self.fiber*=1-gate
        self.temple*=1-gate
        after=sample(self.matte,X,Y)[...,0]
        check=(gate>.65)&(q>start)
        self.stats.update(tested=int(check.sum()),outside=int((check&(before<.5)).sum()),
                          remaining=int((check&(after<.5)).sum()))
        return X,Y,A,B,hidden,normal,skin,phi,gain


class Performer(Player):
    def __init__(self,nex,mesh,fields,endpoint,repair,mask,prepare):
        body=Shell(nex,mesh)
        Actor.__init__(self,body,fields,endpoint,repair,mask,prepare)
        body.matte=self.matte


def repair(a,req,fields):
    start=8
    mesh,assets,endpoint,_,_=fields
    field=assets[0]
    y,x=np.indices((64,96),dtype='f')*8+4
    X,Y,*_=mesh.rays(x,y,endpoint,endpoint)
    u,v=mesh.local(x,y)
    sign=np.sign(endpoint)
    q=-sign*u
    raw,_=mesh.local(X,Y)
    d=-sign*raw
    # Constrain the temple prior to the fitted actor interior.
    limit=.755
    c=.66
    safe=c+(limit-c)*np.tanh(np.maximum(0,d-c)/(limit-c))
    support=smooth((q-.05)/.26)*smooth((1.24-q)/.25)*smooth((v+1.58)/.41)*smooth((1.35-v)/.40)
    shift=np.maximum(0,d-safe)*support
    X+=sign*mesh.c*mesh.scale*shift
    Y+=sign*mesh.s*mesh.scale*shift
    base=interpolate(field,(X-4)/8,(Y-4)/8)
    mask=support[...,None].astype('f')
    job=parse_job(dict(req['job'],
        prompt='macro photograph, human temple skin with subtle pores, edge of dark sideburns, skin texture, soft dark night lighting, extremely close up',
        negative='eye, nose, mouth, face, portrait, head, people, clothes, boats, writing, letters, reflections, bright, sky, blue, green',guidance=3.2))
    require(job.steps-start==a.steps==8,'expected eight local steps')
    require(np.isfinite(base).all() and np.count_nonzero(mask)<1250,'invalid support')
    job.nex=a.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        ids,proof=w.contexts(job,a.weights/'tokenizer',Path(tmp))
        files=w.verified(a.weights)
        host=w.MetalHost(files,ids) if a.backend=='metal' else w.TorchHost(files,ids,a.backend)
        sampler=w.Sampler(job,Path(tmp))
        z=base[None]+sampler.noise*float(sampler.grid[start])
        prev=np.zeros_like(z)
        for i in range(start,job.steps):
            eps=host.predict(z/math.hypot(1,sampler.grid[i]),0,float(sampler.times[i]))
            if i and i==start:
                _,prev=sampler.step(i,z,eps,prev)
            z,prev=sampler.step(i,z,eps,prev)
            z=w.constrain(z,base,sampler.noise,sampler.grid[i+1],1-mask)
    lock=mask[...,0]==0
    require(np.isfinite(z).all() and np.array_equal(z[0][lock],base[lock]) and
            not np.array_equal(z[0][~lock],base[~lock]),'protected latent changed')
    for name,latent in [('prior',base[None]),('side',z)]:
        Image.fromarray(w.rgb8(host.decode(latent)[0])).save(a.out/(name+'.png'))

    stats=dict(side=digest(a.out/'side.png'),prior=digest(a.out/'prior.png'),
               tokenization=proof,locked=int(lock.sum()),mask=w.fingerprint(mask),
               corrected=w.fingerprint(z),host=host.stats())
    return (mesh,assets,endpoint,z[0],mask),stats

def run(a):
    os.environ['NEX_NO_UPDATE']='1'
    started=time.monotonic()
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(),'new folder required')
    a.nex=a.nex.resolve()
    a.cast=CAST
    a.replay=True
    source=m.manifest(a.base/'result.json')
    original=source['identity']
    take=original['take']
    specs,rows,cue=compile_take(a.nex,take)
    data=[orbit.actor_data(a,take['job'],*spec) for spec in specs]
    require(not any(u for _,_,u in data),'sampling forbidden')
    expected=identity(a,take,rows,cue,original['ticks'],[r for r,_,_ in data])
    require(original==expected,'incompatible scene')
    ticks=a.ticks or original['ticks']
    require(ticks and ticks==sorted(set(ticks)) and set(ticks)<=set(original['ticks']),'invalid selection')
    require(len(source['frames'])==len(original['ticks']),'parent length')
    src={r['tick']:r for r in source['frames']}
    for k in ticks:
        p=a.base/f'frame_{k:03d}.png'
        require(not p.is_symlink() and digest(p)==src[k]['sha256'],'changed input')
    a.mp4=len(ticks)==280
    require(not a.mp4 or shutil.which('ffmpeg'),'FFmpeg required')
    program=digest(Path(__file__))
    parent=digest(a.base/'result.json')
    require(a.steps==8 and any(int(rows[k,0])==a.role for k in ticks),'role and budget')
    require(not any(p.resolve() in a.out.resolve().parents for p in (a.cache,a.base,a.weights)),
            'separate output')
    a.out.mkdir(parents=True)
    rebuilt,stats=repair(a,specs[a.role][1],data[a.role][1])
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    players={}
    frames=[]
    try:
        for k in ticks:
            role=int(rows[k,0])
            require(src[k]['role']==role,'wrong frame metadata')
            if role!=a.role:
                name=f'frame_{k:03d}.png'
                m.seal(a.out/name,(a.base/name).read_bytes())
                require(digest(a.out/name)==src[k]['sha256'],'copied frame changed')
                frames.append(src[k])
                continue
            if role not in players:
                players[role]=Performer(a.nex,*rebuilt,prepare)
            frames.append(orbit.save_frame(a.out,k,players,rows,'live',tail))
    finally:
        for player in players.values():
            player.mesh.raster.close()
    media=m.finish(a,cue) if a.mp4 else {}
    if a.mp4:
        require(media['audio']['stems']==source['audio']['stems'],'score changed')
    require(program==digest(Path(__file__)) and parent==digest(a.base/'result.json'),'inputs changed')
    report=dict(source=program,parent=parent,
                frames=frames,unet=a.steps,role=a.role,region=stats,seconds=time.monotonic()-started,rss_bytes=m.rss(),**media)
    m.publish(a.out/'temple.json',report)
    print(orbit.packed({key:sum(f[key] for f in frames if f['role']==a.role) for key in ('tested','outside','remaining')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','weights','cache','base','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=('metal','cpu','cuda'),required=True)
    p.add_argument('--steps',type=int,choices=[8],required=True)
    p.add_argument('--role',type=int,choices=[0,1],required=True)
    p.add_argument('--ticks',type=int,nargs='+')
    run(p.parse_args())
