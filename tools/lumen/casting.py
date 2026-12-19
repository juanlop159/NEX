"""Compile a named role supplied in the prompt and render an unmodified Faro control."""
import contextlib
from pathlib import Path
import re
import sys
import tempfile
import time

from chart import HERE,beacon,orbit,content,digest,m,require


def cast_for(person):
    cast=m.manifest(beacon.CAST)
    if person is None:
        return cast
    require(type(person) is list and len(person)==3,'name, seed and description')
    name,seed,description=person
    require(type(name) is str and re.fullmatch('[a-z][a-z0-9]{0,23}',name) and
            name not in [r[0] for r in cast] and type(seed) is int and 1<=seed<=2147473000 and
            type(description) is str and description.strip() and len(description)<=98 and
            description.isascii() and description.isprintable(),'invalid or existing actor')
    return cast+[[name,seed,description,3,4]]


def plan(nex,line,person):
    require(line.isprintable() and 5<=len(line)<=220,'one scene')
    direction,*edits=line.split('+')
    require(len(edits)<=4 and len(edits)==len(set(edits)),'duplicate or excessive cues')
    job=orbit.brief(nex,direction.strip(),cast_for(person))
    require(not person or person[0]==job['pair'][0],'first actor must match the description')
    return beacon.change(dict(version='nex-beacon/1',job=job,
               actor=dict(amplitude=1,nod=0,pace=1,peak=60),speed=1.,density=.55,follow=False),edits)


def compile_scene(nex,take,person):
    if not person:
        return beacon.compile_take(nex,take)
    specs,rows,cue=beacon.axis.timeline(nex,take['job'],take['actor'],cast_for(person))
    stage=beacon.control(nex,rows,take['speed'],take['density'])
    return specs,stage,beacon.track(stage,cue) if take['follow'] else cue


def render(a,take,compiled,person):
    """One explicit budget for the two actors. Caller owns path and option validation."""
    start=time.monotonic()
    specs,rows,cue=compiled
    limit=beacon.budget(a.cache,specs)
    require(a.steps>=limit and (not a.resume or limit==0),'insufficient budget or stale cache')
    a.replay=not limit
    with tempfile.TemporaryDirectory() as root,contextlib.redirect_stdout(sys.stderr):
        a.cast=Path(root)/'cast.json'
        a.cast.write_text(orbit.packed(cast_for(person)))
        actors=[orbit.actor_data(a,take['job'],*x) for x in specs]
    cost=sum(data[2] for data in actors)
    require(cost<=limit,'budget exceeded')
    ticks=list(range(280))
    identity=beacon.identity(a,take,rows,cue,ticks,[data[0] for data in actors])
    identity['casting']=dict(person=person,script=digest(HERE/'casting.py'))
    doc=m.checkpoint(a,identity,ticks)
    frames=doc['frames']
    run=dict(first=len(frames),unet=cost,count=0)
    doc['runs'].append(run)
    players={}
    try:
        prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
        for k in ticks[len(frames):]:
            role=int(rows[k,0])
            if role not in players:
                players[role]=beacon.Player(a.nex,*actors[role][1],prepare)
            frames.append(orbit.save_frame(a.out,k,players,rows,'live',tail))
            run.update(count=len(frames)-run['first'],seconds=time.monotonic()-start,rss_bytes=m.rss())
            m.publish(a.out/'progress.json',doc)
    finally:
        for player in players.values():
            player.mesh.raster.close()
    a.mp4=True
    output=m.finish(a,cue)
    require(identity['sources']==beacon.sources() and identity['nex']==digest(a.nex)
            and identity['casting']['script']==digest(HERE/'casting.py'),'renderer changed')
    run.update(seconds=time.monotonic()-start,rss_bytes=m.rss())
    m.publish(a.out/'result.json',dict(doc,**output))
    return cost
