"""Sample an actor's newly exposed temple and jaw. No input photography."""
import argparse
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from PIL import Image
import numpy as np

from mesh import HERE, Mesh, m, w, require, plate, STATION, QUAY, digest, content, smooth, interpolate
from worker import integer, parse_job

SCENES={'rail':STATION,'pier':QUAY}


def version():
    return dict(base=content(m.sources()),**{name:digest(HERE/name) for name in
                ('shell.nex','mesh.py','sculpt.py')})


def plan(name,side,place,cast=m.DEFAULT):
    require(isinstance(name,str) and name.isalnum() and name.isascii() and name.islower()
            and 1<=len(name)<=24 and type(side) is int and side in (-1,1) and place in SCENES,'actor')
    spec=plate(name,side,SCENES[place],cast=cast)
    r=spec['role']
    require(integer(r['attempts'],1,4) and integer(r['blink'],1,4) and
            integer(r['seed'],1,2147473000) and type(r['text']) is str and
            r['text'].isascii() and r['text'].isprintable() and 1<=len(r['text'])<=98,'cast limits')
    return spec


def task(spec,angle,start,seed):
    require(type(angle) is int and 26<=angle<=38 and type(start) is int and start in (0,4,7,10)
            and integer(seed,1,2147483646),'invalid turn')
    r=spec['role']
    side='right' if r['side']==1 else 'left'
    job=dict(width=768,height=512,steps=16,regions=[],guidance=5.2,seed=seed,
        prompt='close up portrait of one '+r['text']+', three quarter view facing '+side+
               ', anatomically correct, realistic skin and hair texture, film photograph, night',
        negative='deformed face, duplicate eyes, double face, extra ear, illustration, lettering, open mouth, blur, watermark')
    parse_job(job)
    return dict(job=job,start=start,yaw=r['side']*angle)


def project(mesh,field,yaw):
    y,x=np.indices((64,96),dtype='f')*8+4
    u,v=mesh.local(x,y)
    X,Y,_,_,hidden,*_=mesh.rays(x,y,yaw,yaw)
    base=interpolate(field,(X-4)/8,(Y-4)/8)
    # A guard band includes foreshortened texture between the visible face
    # and the hidden side. Protect the facial triangle and the far background.
    q=np.sign(yaw)*u
    mask=smooth((-q-.27)/.37)*smooth((q+1.63)/.32)
    chin=smooth((v-1.21)/.29)*smooth((1.1-abs(u))/.33)
    mask=np.maximum(mask,chin)*smooth((v+1.32)/.45)*smooth((1.79-v)/.34)
    mask=np.maximum(mask,hidden.astype('f')).astype('f')
    stable=(q>-.25)&(q<1.04)&(v>-.27)&(v<1.19)
    require(hidden.any() and stable.sum()>=100 and not mask[stable].any()
            and np.count_nonzero(mask)<1550,'repair support')
    return base,mask[...,None],int(hidden.sum())


def inputs(a,spec,request):
    host=SimpleNamespace(**dict(vars(a),mode='clean',steps=0))
    meta,fields=m.verified_plate(host,spec)
    mesh=Mesh(a.nex,meta['info'])
    base,mask,hidden=project(mesh,fields[0],request['yaw'])
    ident=dict(version='nex-orbit-key/1',source=version(),plate=meta['plate'],request=request,
               mask=w.fingerprint(mask),base=w.fingerprint(base),hidden=hidden,backend=a.backend,
               weights=w.WEIGHTS,nex=digest(a.nex))
    return ident,meta,mesh,fields,base,mask,host.steps


def run(a):
    started=time.monotonic()
    os.environ['NEX_NO_UPDATE']='1'
    require(__debug__ and not a.out.exists() and not a.out.is_symlink(),'new output')
    spec=plan(a.actor,a.side,a.place,m.manifest(a.cast) if a.cast else m.DEFAULT)
    request=task(spec,a.angle,a.start,a.seed)
    ident,meta,mesh,fields,base,mask,steps=inputs(a,spec,request)
    job=parse_job(request['job'])
    job.nex=a.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        ids,proof=w.contexts(job,a.weights/'tokenizer',Path(tmp))
        files=w.verified(a.weights)
        host=w.MetalHost(files,ids) if a.backend=='metal' else w.TorchHost(files,ids,a.backend)
        sampler=w.Sampler(job,Path(tmp))
        z=base[None]+sampler.noise*float(sampler.grid[a.start])
        prev=np.zeros_like(z)
        for i in range(a.start,job.steps):
            eps=host.predict(z/math.hypot(1,sampler.grid[i]),0,float(sampler.times[i]))
            if i and i==a.start:
                _,prev=sampler.step(i,z,eps,prev)
            z,prev=sampler.step(i,z,eps,prev)
            z=w.constrain(z,base,sampler.noise,sampler.grid[i+1],1-mask)
    locked=mask[...,0]==0
    require(not steps if a.replay else True,'resampled plate')
    require(z.shape==(1,64,96,4) and np.isfinite(z).all() and np.array_equal(z[0][locked],base[locked])
            and not np.array_equal(z[0][~locked],base[~locked]),'repair escaped')
    require(ident['source']==version() and ident['nex']==digest(a.nex),'changed code')
    a.out.mkdir(parents=True)
    m.seal(a.out/'side.f32',z.astype('<f4').tobytes())
    for name,latent in [('prior',base[None]),('side',z)]:
        Image.fromarray(w.rgb8(host.decode(latent)[0])).save(a.out/(name+'.png'))
    Image.fromarray(np.uint8(mask[...,0]*255)).resize((768,512),Image.Resampling.NEAREST).save(a.out/'mask.png')
    doc=dict(identity=ident,unet=steps+job.steps-a.start,plate_steps=steps,locked=int(locked.sum()),
             tokenization=proof,sha256=w.fingerprint(z),host=host.stats(),rss_bytes=m.rss(),
             png=digest(a.out/'side.png'),control=digest(a.out/'prior.png'),matte=digest(a.out/'mask.png'),
             seconds=time.monotonic()-started)
    m.publish(a.out/'side.json',doc)
    print(a.out.name,ident['hidden'],doc['unet'],round(doc['seconds'],2),doc['rss_bytes'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','out','cache','weights','cast'):
        cli.add_argument('--'+name,type=Path,required=name!='cast')
    cli.add_argument('--backend',required=True,choices=['metal','cpu','cuda'])
    cli.add_argument('--place',required=True,choices=SCENES)
    cli.add_argument('--actor',required=True)
    for name in ('side','angle','start','seed'):
        cli.add_argument('--'+name,type=int,required=True)
    cli.add_argument('--replay',action='store_true',help='reuse an existing frontal plate for a new turn')
    run(cli.parse_args())
