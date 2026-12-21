"""Read-only night assets, editable NEX acting cues and a shared picture/sound clock."""
import copy
from pathlib import Path
import hashlib
import json
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tools/casting'))
from fit import fit,NEURAL
from stages import stage,lids,anchors,manifest,matte,location
from take import sources,publish,digest,require
from attention import score
from camera import rigged_head,expose,shower
from articulation import interpolate
from direction import phrase
from depth_take import rgb8
from film import sound,write_movie
from nocturne import full,lighting,light_frame
from optics import lens
from parallax import smooth
from portrait_take import decoder
from render import vector,WEIGHTS
from glints import glints
from gesture import Gesture,displacement,enabled
from eyelid import partial,aligned_features


def fingerprint(nex):
    paths=[ROOT/'dirige',ROOT/'actua',ROOT/'rueda',ROOT/'nocturno',ROOT/'retrato',ROOT/'tools/lumen/registration.nex',
           ROOT/'tools/lumen/portrait.nex',HERE/'direct.nex',HERE/'light.nex',HERE/'glints.py',HERE/'eyelid.py',
           HERE/'counterpose.py',HERE/'contact.py',HERE/'release_lips.nex',HERE/'aperture.nex',
           HERE/'gesture.nex',HERE/'gesture.py',HERE/'iris.nex',HERE/'registration.py',
           HERE/'transport.py',HERE/'inertia.nex',HERE/'cascade.nex',
           HERE/'performance.py',HERE/'checkpoints.py',NEURAL/'performances/passage.json',ROOT/'lib/score.nex',
           ROOT/'lib/score_render.nex',ROOT/'lib/music.nex',ROOT/'lib/json.nex']
    return dict(nex=digest(nex),decoder=WEIGHTS['taesd_decoder'],engine=sources(),
                director={str(p.relative_to(ROOT)):digest(p) for p in paths})


def latitude(linear,head,uv):
    # A continuous shoulder in scene-linear light before corneal reflections,
    # plate and weather. Use one gain for all channels so hue stays fixed.
    # A value of .72 is approximately code 220 after the display transfer.
    peak=linear.max(axis=2)
    y,x=np.nonzero(peak>.72)
    if not len(y):
        return
    face=full(interpolate(head.face[...,None],(uv[...,0]-1)*.5,(uv[...,1]-1)*.5))
    p=peak[y,x]
    delta=p-.72
    target=.72+delta/(1+delta/.27)
    # Restore only measured, sub-shoulder texture. Bound both sides by
    # the remaining headroom so no detail can exceed its original peak.
    neighbours=np.pad(peak,2,mode='edge')
    average=sum(neighbours[y+j,x+i] for j in (0,2,4) for i in (0,2,4))/9
    reserve=np.minimum(.99-target,p-target)
    target+=.68*reserve*np.tanh((p-average)/.083)
    gain=1+np.clip(face[y,x,0],0,1)*(target/p-1)
    linear[y,x]*=gain[:,None]


def live(line):
    return enabled(line) or line.rstrip(' ').split(' ')[-1]=='vivo'


def program(nex,line,mode='run'):
    require(0<len(line)<=192 and line.isprintable() and line.isascii(),'expected short ASCII direction')
    if line=='original':
        return manifest(NEURAL/'performances/arrival.json'),5,[]
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'direction.txt').write_text(line,encoding='ascii')
        if live(line):
            data=[manifest(NEURAL/'performances'/(name+'.json'))['blinks'] for name in ('arrival','passage')]
            (Path(td)/'blinks.json').write_text(json.dumps(data),encoding='ascii')
        proc=subprocess.run([nex,mode,HERE/'direct.nex'],cwd=td,capture_output=True,timeout=30)
    require(proc.returncode==0,'invalid direction or beat too short. Try izq18 duda der14 sonrie piano')
    lines=proc.stdout.splitlines()
    ticks,rate,voice,count=map(int,vector(lines[0],4))
    require(ticks in (160,280) and rate==20 and voice in (1,2,5) and
            1<=count<=ticks//40 and len(lines)==2*count+1+int(live(line)),'invalid cue stream')
    source='arrival' if ticks==160 else 'passage'
    spec=manifest(NEURAL/'performances'/(source+'.json'))
    require(spec['fps']==rate and spec['intervals']==ticks,'wrong clock')
    if live(line):
        blinks=vector(lines.pop(),len(spec['blinks']))
        require(np.all(blinks==np.floor(blinks)),'invalid fixation')
        spec['blinks']=blinks.astype(int).tolist()
    spec['cues']=[vector(x,9).tolist() for x in lines[1::2]]
    hits=[]
    for cue,raw in zip(spec['cues'],lines[2::2],strict=True):
        note=vector(raw,6).tolist()
        for j in (0,1,2,5):
            require(note[j].is_integer(),'noninteger note')
            note[j]=int(note[j])
        k,pitch,duration,gain,pan,kind=note
        require(k==round(rate*cue[1]) and 0<=k<ticks and 24<=pitch<=100 and kind==voice
                and 1<=duration<=min(ticks-k,80) and -1<=pan<=1 and 0<gain<=1,'bad note')
        hits.append(note)
    return spec,voice,hits


def compile_take(nex,line,side,seed,rain):
    spec,voice,hits=program(nex,line)
    rows=score(nex,spec)
    signals=lighting(nex,rows,20,side,2.5)
    n=len(rows)-1
    notes=phrase(n//20)+hits
    accent=int(signals[:-1,2].argmax())
    require(30<=accent<n-30 and len(notes)<=96,'sound timing')
    cue=dict(voice=voice,seed=seed,rail=0,rain=int(rain),notes=notes,frames=n,fps=20,
             accent=accent,pan=(signals[:-1,0]/1.4).tolist(),power=signals[:-1,2].tolist())
    plan=dict(version='nex-direction/1',line=line,frames=n,fps=20,samples=n*2400,
              unet=0,turns=[round(x[8]*2.5,6) for x in spec['cues']],voice=voice,
              beats=[note[0] for note in hits],accent=accent)
    return plan,spec,rows,signals,cue


def geometry(nex,signals,mode='run'):
    with tempfile.TemporaryDirectory() as td:
        publish(Path(td)/'rays.json',signals.tolist())
        raw=subprocess.check_output([nex,mode,HERE/'light.nex'],cwd=td,timeout=30)
    rays=np.stack([vector(line,16) for line in raw.splitlines()]).reshape(-1,2,2,4)
    require(len(rays)==len(signals) and np.isfinite(rays).all() and
            np.all((rays[...,2:]>0)&(rays[...,2:]<=1)),'invalid light packet')
    return rays


def identity(a):
    prior=manifest(a.source/'result.json')
    require(prior['version'] in ('nex-night/1','nex-night-assets/1') and prior['programs']['nex']==digest(a.nex),
            'expected a night from this NEX binary')
    require(type(prior['rain']) is bool and type(prior['side']) is int and prior['side'] in (-1,1),
            'invalid weather or key')
    folder=a.source/'assets'
    actor,pose,scene=[folder/k for k in ('actor','pose','scene')]
    for path in [folder,actor,pose,scene]:
        require(path.is_dir() and not path.is_symlink(),'missing or linked assets')
    doc=manifest(actor/'result.json')
    receipt=manifest(actor/'actor.json')
    require(doc['version']=='nex-portrait/1' and doc['geometry']['accepted'] is True and
            prior['parent']==doc['receipt']==digest(actor/'actor.json') and
            not (actor/'subject.png').is_symlink() and doc['image_sha256']==digest(actor/'subject.png') and
            doc['program']==digest(ROOT/'tools/lumen/portrait.nex'),'different portrait')
    job=receipt['job']
    require(prior['seed']==job['seed'] and len(prior['stages'])==3,'different take')
    text=job['prompt'].removeprefix('natural color photograph, ').removesuffix(
        ', head and shoulders, direct gaze, diffuse daylight, 85mm lens')
    with tempfile.TemporaryDirectory() as td:
        plan=runpy.run_path(str(ROOT/'retrato'))['plan']
        require(plan(a.nex,text,job['seed'],Path(td))==(job,text),'unexpected portrait')
    req=SimpleNamespace(nex=a.nex,backend=receipt['backend'],replay=True,assets=folder,log=[])
    require(req.backend in ('metal','cpu','cuda'),'invalid backend')
    stage(req,actor,NEURAL/'portrait_cast.py',job)
    face=fit(a.nex,actor/'subject.png',job,text)
    require(doc['geometry']['eyes']==face['rig']['eyes'] and
            doc['geometry']['face']==face['boxes']['face'],'different landmarks')
    alignment=runpy.run_path(str(ROOT/'nocturno'))['align'](a.nex,actor,face)
    blink=lids(face['rig'],text,2)
    spec=location(face,text,prior['place'],1+(job['seed']+699)%2147483605,True,1)
    stage(req,pose,NEURAL/'portrait_cast.py',blink,actor)
    if prior.get('contour') is not None:
        from contour import adapt
        spec,check=adapt(a.nex,actor,pose,face['rig'],spec)
        require(check==prior['contour'],'different contour measurement')
    production=a.source/'production.json'
    require(manifest(production)['scene']==spec and prior['production']==digest(production),
            'different scene production')
    from backdrop import layered,verified_target
    stage(req,scene,NEURAL/'recast.py',spec,actor,plate=layered(prior.get('contour')))
    for prev,item in zip(prior['stages'],req.log,strict=True):
        require(item['cached'] and all(item[k]==prev[k] for k in ('stage','receipt','image','unet')),
                'different actor, pose or scene')
    target=verified_target(SimpleNamespace(nex=a.nex,actor=actor,scene=scene,pose=pose),
                           face['rig'],face['style'],spec,prior.get('contour'))
    require(target[3]==[0,0] and target[4]==doc['receipt'],'unsupported registration')
    return prior,req.log,face,alignment,spec,target


def soundtrack(a,programs):
    source=None
    side,seed,rain=1,1,False
    if a.source:
        require((a.source/'result.json').is_file() and not (a.source/'result.json').is_symlink(),'missing or linked night')
        source=digest(a.source/'result.json')
        prior=identity(a)[0]
        side,seed,rain=prior['side'],prior['seed'],prior['rain']
    plan,spec,_,_,cue=compile_take(a.nex,a.line,side,seed,rain)
    audio=sound(a,cue)
    require(programs==fingerprint(a.nex) and (not a.source or source==digest(a.source/'result.json')),
            'program or source changed')
    publish(a.out/'result.json',dict(version='nex-directed-sound/1',source=source,programs=programs,
                                     plan=plan,timing=spec,cue=digest(a.out/'cue.json'),audio=audio))
    return dict(frames=0,unet=0,samples=plan['samples'],accent_sample=audio['accent_sample'])


def render(a,start,programs):
    from depth_keys import rss
    import time
    require((a.source/'result.json').is_file() and not (a.source/'result.json').is_symlink(),'missing or linked night')
    stamp=digest(a.source/'result.json')
    prior,assets,face,alignment,scene,target=identity(a)
    plan,spec,rows,signals,cue=compile_take(a.nex,a.line,prior['side'],prior['seed'],prior['rain'])
    n=plan['frames']
    ticks=a.preview if a.preview else list(range(n))
    require(min(ticks)>=0 and max(ticks)<n,'frame out of range')
    rays=geometry(a.nex,signals[:-1]) if a.reflejos else None
    state,shut,rig,shift,_,backend=target
    head,protect=rigged_head(rig,matte(a.nex,scene))
    from backdrop import Backdrop,layered
    backdrop=Backdrop(a.source/'assets',face['rig'],prior['contour']) if layered(prior.get('contour')) else None
    volume=None
    if a.volumen:
        from transport import trajectory
        locks=getattr(a,'mechon',False)
        require(not locks or backdrop is not None,'--mechon requires a measured --contorno night')
        model,motion=trajectory(a.nex,head,protect,a.source/'assets/actor/subject.png',
                                signals[:,4],backdrop.alpha if locks else None)
        volume=model.audit(signals[:-1,4],motion)
        volume['maps']={}
        worst=volume['minimum']
    else:
        worst=min(head.project(angle)[2] for angle in np.unique(signals[:-1,4]))
    path=a.weights/'taesd_decoder.safetensors'
    require(path.is_file() and not path.is_symlink() and digest(path)==WEIGHTS['taesd_decoder'],
            'expected the verified TAESD decoder')
    from checkpoints import Frames
    vivid=live(plan['line'])
    cache=Frames(a.cache,stamp,programs,backend,face)
    decode=None
    drops=shower(a.nex,n,.36) if prior['rain'] else None
    frames=[]
    optical,style,iris=rig,face['style'],None
    if a.iris:
        from registration import register
        optical,style,iris=register(a.nex,a.source/'assets/actor/subject.png',rig,style,alignment)
    acting=None
    expression=head
    if enabled(plan['line']):
        acting=Gesture(a.nex,spec,a.source/'assets/actor/subject.png',optical,style,rows)
        # The neutral head and all pose-dependent light geometry stay fixed.
        # Only animate features in the registered frame of the two eyes.
        expression=copy.copy(head)
        expression.rig=optical
    lips=None
    if getattr(a,'matiz',None):
        from contact import Contact
        require(acting is not None and a.iris and a.volumen and a.reflejos and a.parpado,
                'expected a gesture with --cine')
        lips=Contact(a.nex,a.matiz,a.source/'assets/actor',face,spec,a.out/'matiz')
    for k in ticks:
        row,s=rows[k],signals[k]
        # The same angle can have a different incoming velocity after an edit.
        transport=None
        if volume is not None:
            uv,normal,step=model.project(s[4],motion[k])
            # Different spring histories eventually produce exactly the same
            # sampling grid. Key the decoder by those bytes, never a threshold.
            grid=hashlib.sha256(uv.tobytes()).hexdigest()
            volume['maps'][str(k)]=grid
            # The fold margin is part of the frame record even when the
            # inverse grid rounds to the same float32 coordinates.
            transport=[grid,step]
        else:
            uv,normal,step=head.project(s[4])
        dest=a.out/f'frame_{k:03d}.png'
        align=a.parpado and partial(row[8])
        if iris and iris['applied'] and row[8]<.86:
            transport=[transport,iris]
        if vivid:
            transport=['vivo/1',transport]
        if acting:
            transport=['gesto/1',acting.offsets,acting.packets[k].tolist(),acting.gazes[k].tolist(),transport]
        if lips:
            transport=['matiz/1',lips.stamp,float(lips.amount[k]),float(lips.pull[k]),transport]
        slot=cache.slot(k,row,s,None if rays is None else rays[k],
                        None if drops is None else drops[k],align,transport)
        if cache.load(slot,dest,k):
            frames.append(dict(tick=k,sha256=digest(dest),step=step,signal=s.tolist(),controls=row.tolist()))
            continue
        if decode is None:
            prepare,decode=decoder(path,backend)
            field,closed=prepare(state),prepare(shut)
            if lips:
                rest=prepare(lips.z)
        pose=row
        local=uv
        if acting:
            pose=acting.gazes[k]
            local=displacement(uv,optical,acting.offsets,acting.packets[k])
        features=(aligned_features(expression,local,pose,field,closed) if align
                  else expression.features(local,pose,field,closed))
        def expose_face(surface):
            rgb=decode(surface)
            linear=light_frame(rgb,head,uv,normal,s)
            inside=interpolate(protect[...,None],(uv[...,0]-1)*.5,(uv[...,1]-1)*.5)
            support=full(inside)[...,0]
            shadow=1-smooth(linear.mean(axis=2)/.11)
            linear+=np.clip(rgb,0,1)**2.2*(shadow*support)[...,None]*np.array([.116,.089,.076],dtype='f')
            if vivid:
                latitude(linear,head,uv)
            return linear,support

        # The residual decoder, the emissive light estimator and highlight
        # recovery all consult neighbours. A latent edit mask by itself is
        # insufficient. Resolve both alternatives through the last spatial
        # filter, then restrict the result in moving head coordinates.
        linear,support=expose_face(features)
        if lips and lips.amount[k]!=1:
            from contact import confine
            lips.apply(k,features,uv,local,optical,pose,field,rest)
            modified,_=expose_face(features)
            confine(linear,modified,full(uv),optical['mouth'])
        if rays is not None:
            glints(linear,uv,optical,style,pose,s,rays[k],vivid)
        else:
            lens(linear,uv,optical,style,shift,pose,s)
        if backdrop is not None:
            support=backdrop.compose(linear,uv)
        if drops is not None:
            expose(linear,drops[k],float(s[2]),support)
        require(np.isfinite(linear).all(),'nonfinite frame')
        Image.fromarray(rgb8(np.maximum(linear,0)**(1/2.2))).save(dest,compress_level=2)
        cache.save(slot,dest,k)
        frames.append(dict(tick=k,sha256=digest(dest),step=step,signal=s.tolist(),controls=row.tolist()))
    # The neural pose is an image state. Only the new score chooses when to close the lids.
    if a.preview:
        publish(a.out/'cue.json',cue)
        audio=exports=None
    else:
        audio=sound(a,cue)
        exports=write_movie(a,n,portable=True)
    require(programs==fingerprint(a.nex) and stamp==digest(a.source/'result.json')
            and digest(path)==WEIGHTS['taesd_decoder'],'program, source or decoder changed')
    report=dict(version='nex-directed/1',source=stamp,parent=prior['parent'],stages=assets,
                backend=backend,programs=programs,plan=plan,timing=spec,frames=frames,
                cue=digest(a.out/'cue.json'),rain=prior['rain'],side=prior['side'],minimum_step=worst,
                alignment=alignment,iris=iris,volume=volume,reused=cache.used,reflections=a.reflejos,eyelid=a.parpado,preview=bool(a.preview),
                audio=audio,exports=exports,rss_bytes=rss(),seconds=time.monotonic()-start)
    if lips:
        report['matiz']=lips.info
    if acting:
        report['gesture']=acting.info
    publish(a.out/'result.json',report)
    return dict(frames=len(frames),reused=len(cache.used),unet=0,samples=0 if a.preview else plan['samples'],
                backend=backend,minimum_step=worst,**({'cascade':volume['cascade']} if volume and 'cascade' in volume else {}))
