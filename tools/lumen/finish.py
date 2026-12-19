"""Apply a material pass without re-running diffusion or altering the source take."""
import io
import os
import tempfile
import time
from types import SimpleNamespace

from chart import HERE,Chart,Path,Image,control,beacon,digest,require,m,content,np
from light import Material
from studio import takes


def sources():
    return dict(prism=digest(HERE.parent/'prism/prism_surface.py'),
                optics=digest(HERE.parent/'prism/cornea.nex'),
                material=digest(HERE.parent/'prism/material.py'),
                selector=digest(HERE.parent/'beacon/select.nex'),
                cli=digest(HERE.parents[1]/'lumen'),
                **{f:digest(HERE/f) for f in ('chart.py','casting.py','light.py','surface.nex','finish.py')})


def validate(path,sha):
    require(path.is_file() and not path.is_symlink() and digest(path)==sha,'input changed '+path.name)
    return path


def export(a,source,audio):
    stems=audio['stems']
    require(set(stems)=={'resonance','accent','music','air'},'incomplete stems')
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        temp=Path(tmp)
        for k in range(280):
            name=f'frame_{k:03d}.png'
            os.link(a.out/name,temp/name)
        for stem,sha in stems.items():
            name=stem+'.wav'
            data=source/name
            m.seal(temp/name,validate(data,sha).read_bytes())
            validate(temp/name,sha)
        exports=m.write_movie(SimpleNamespace(nex=a.nex,out=temp,mp4=True),280)
        for name in [*(s+'.wav' for s in stems),*exports]:
            dst=a.out/name
            if dst.exists():
                validate(dst,digest(temp/name))
            else:
                os.link(temp/name,dst)
    return dict(audio=dict(stems=stems,lufs=audio['lufs'],accent_sample=audio['accent_sample'],
                           copied=True),exports=exports)


def grade(a,source):
    start=time.monotonic()
    record,specs,rows,cue=control(a.nex,source)
    old=record['identity']
    index=0
    if a.actor:
        require(a.actor in old['take']['job']['pair'],'unknown actor')
        index=old['take']['job']['pair'].index(a.actor)
    actor=old['take']['job']['pair'][index]
    ticks=takes.select(a.nex,rows,'giro') if a.photos else list(range(280))
    for k in ticks:
        validate(source/f'frame_{k:03d}.png',record['frames'][k]['sha256'])
    if not a.photos:
        for name in ('music','air','accent','resonance'):
            validate(source/(name+'.wav'),record['audio']['stems'][name])
    version=sources()
    projection=Chart(a.nex,a.cache,old,specs,index)
    material=None
    try:
        material=Material(a.nex,projection,rows,a.tint)
        check=dict(version='nex-lumen/1',actor=actor,tint=material.tint,noise=material.noise,
                   subject=digest(projection.path),source=digest(source/'result.json'),
                   base=old['nex'],programs=version)
        ident=dict(old,nex=digest(a.nex),ticks=ticks,lumen=check)
        work=m.checkpoint(a,ident,ticks)
        frames=work['frames']
        first=len(frames)
        if a.pause:
            require(a.pause<len(ticks)-first,'pause past end')
        run=dict(first=first,unet=0,count=0)
        work['runs'].append(run)
        for k in ticks[first:]:
            name=f'frame_{k:03d}.png'
            item=record['frames'][k].copy()
            p=validate(source/name,item['sha256'])
            if item['role']==index:
                with Image.open(p) as im:
                    require(im.size==(704,396) and im.mode=='RGB','expected RGB')
                    pixels,stats=material.frame(np.asarray(im),k)
                buf=io.BytesIO()
                Image.fromarray(pixels).save(buf,format='PNG',compress_level=2)
                m.seal(a.out/name,buf.getvalue())
                item.update(sha256=digest(a.out/name),**stats)
            else:
                m.seal(a.out/name,p.read_bytes())
                validate(a.out/name,item['sha256'])
            frames.append(item)
            run.update(count=len(frames)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',work)
            if run['count']==a.pause:
                return dict(paused=len(frames),unet=0)
    finally:
        projection.close()
        if material:
            material.close()
    media={} if a.photos else export(a,source,record['audio'])
    require(sources()==version and digest(a.nex)==ident['nex'] and
            check['source']==digest(source/'result.json') and check['subject']==digest(projection.path),
            'source or renderer changed')
    run.update(seconds=time.monotonic()-start,rss_bytes=m.rss())
    m.publish(a.out/'result.json',dict(work,**media))
    return dict(frames=len(frames),resumed=first,unet=0)
