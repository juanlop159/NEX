"""Execute one calibrated take. Ordinary takes and sound continue to use the Faro engine."""
import contextlib
import importlib.util
import shutil
import sys
import time

from material import HERE,COST,beacon,key,digest,content,m,orbit,require,Player
from prism_surface import correct,path_for
from fidelity import Preserve
import prism_lids as lids
from assets import paths

loader=importlib.util.spec_from_file_location('faro_takes',beacon.HERE/'take.py')
takes=importlib.util.module_from_spec(loader)
loader.loader.exec_module(takes)


def sources():
    return dict(beacon=beacon.sources(),cli=digest(HERE.parents[1]/'prism'),**{name:digest(HERE/name) for name in
        ('material.nex','cornea.nex','material.py','prism_lids.py','prism_surface.py','fidelity.py','studio.py')})


def cost(a,spec):
    # Full upper bound until an existing receipt names the actor.
    full=COST+lids.STEPS
    if not a.cache or not a.backend:
        return full
    directory,_=paths(a.cache,spec)
    if not directory.exists():
        return full
    require(not directory.is_symlink(),'linked plate')
    info=m.manifest(directory/'plate.json')['info']
    source=key(a,spec['role'],info)
    cache=path_for(a.cache,source)
    require(not cache.is_symlink(),'linked material')
    if not cache.exists():
        return full
    recipe=lids.recipe(a,info,digest(cache/'surface.json'))
    return 0 if lids.paths(a.cache,recipe).exists() else lids.STEPS


def project(a,name,only_plan=False):
    """Always plan the same scene. Change only the requested actor's appearance."""
    require(not a.audio and not a.base and '/' not in a.line,'correction requires one visual take')
    a.cast=beacon.CAST
    a.nex=a.nex.resolve()
    take=beacon.plan(a.nex,a.line)
    pair=take['job']['pair']
    require(name in pair,'actor outside the take')
    index=pair.index(name)
    specs,rows,cue=beacon.compile_take(a.nex,take)
    picks=takes.select(a.nex,rows,a.theme)
    ticks=picks if a.photos else list(range(280))
    limit=beacon.budget(a.cache,specs)
    extra=cost(a,specs[index][0])
    if only_plan:
        require(not a.resume and a.pause_after is None,'choose a delivery mode')
        return dict(new=[len(ticks)],picks=[picks],max_unet=limit+extra)
    require(__debug__ and (a.render or a.photos) and a.backend in ('cpu','metal','cuda')
            and a.cache and a.weights and a.out,'visual setup')
    require(a.steps>=limit+extra and (not a.resume or limit+extra==0),'insufficient steps or missing resume cache')
    require(a.out.name not in ('','..','.') and not a.out.is_symlink() and
            a.resume==a.out.exists(),'new or unfinished output')
    require(a.pause_after is None or 0<a.pause_after<len(ticks),'invalid pause')
    for path in [a.cache,a.weights]:
        x,y=path.resolve(),a.out.resolve()
        require(not path.is_symlink() and x!=y and x not in y.parents and y not in x.parents,
                'separate output directory')
    a.mp4=not a.photos
    require(not a.mp4 or shutil.which('ffmpeg'),'missing ffmpeg')
    a.replay=a.resume or not limit
    started=time.monotonic()
    version=sources()
    if a.resume:
        partial=m.manifest(a.out/'progress.json')
        require(partial['identity']['prism']['actor']==name and partial['identity']['take']==take,
                'different actor or scene')
    with contextlib.redirect_stdout(sys.stderr):
        data=[orbit.actor_data(a,take['job'],*s) for s in specs]
        spent=sum(d[2] for d in data)
        require(spent<=limit,'sampling overrun')
        edited,proof,learned=correct(a,specs[index][0],data[index][1],extra)
    require(learned<=extra,'material overrun')
    identity=beacon.identity(a,take,rows,cue,ticks,[d[0] for d in data])
    identity.update(prism=dict(actor=name,correction=proof,sources=version,theme=a.theme))
    work=m.checkpoint(a,identity,ticks)
    done=work['frames']
    first=len(done)
    require(a.pause_after is None or a.pause_after<len(ticks)-first,'pause past end')
    run=dict(first=first,unet=spent+learned,correction=learned,count=0)
    work['runs'].append(run)
    players={}
    try:
        for k in ticks[first:]:
            role=int(rows[k,0])
            if not players:
                prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
            if role not in players:
                if role==index:
                    players[role]=Preserve(a.nex,edited,prepare,proof,rows,data[role][1])
                else:
                    players[role]=Player(a.nex,*data[role][1],prepare)
            done.append(orbit.save_frame(a.out,k,players,rows,'live',tail))
            run.update(count=len(done)-first,seconds=time.monotonic()-started,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',work)
            if a.pause_after==run['count']:
                return dict(paused=len(done),unet=run['unet'])
    finally:
        for player in players.values():
            player.mesh.raster.close()
            if isinstance(player,Preserve):
                player.base.mesh.raster.close()
    media=m.finish(a,cue) if a.mp4 else {}
    require(version==sources() and identity['nex']==digest(a.nex),'source changed')
    run.update(seconds=time.monotonic()-started,rss_bytes=m.rss())
    m.publish(a.out/'result.json',dict(work,**media))
    return dict(frames=len(done),resumed=first,unet=run['unet'],picks=picks)
