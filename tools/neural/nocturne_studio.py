"""Plan the Sol night study, then run only missing stages on an explicit host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from attention import score
from depth_keys import publish
from nocturne import lighting
from portrait_cast import anchor, manifest
from recast import matte, scene
from render import HERE, digest
from weather import binding
from worker import require


def plan(a):
    actor = manifest(HERE/'portraits/sol-1721.json')
    pose = manifest(HERE/'portraits/sol-lids.json')
    shot = manifest(a.street)
    timing = manifest(a.score)
    require(not (a.pose or a.scene) or a.actor,'cached pose or scene requires matching actor')
    fields = matte(a.nex,shot)
    rig = binding(manifest(HERE/'portraits/sol-rig.json'),manifest(HERE/'portraits/sol-style.json'),
                  shot['shift'])
    for x,y,r,*_ in rig['eyes']+[rig['mouth']]:
        for u in [x-r,x,x+r]:
            require(fields[int(y//8),int(u//8),0]==1,'outline does not protect face')
    rows = score(a.nex,timing)
    lighting(a.nex,rows,timing['fps'],a.side,a.turn)
    require(0<=a.turn<=2.5 and -1<=a.wind<=1,'bounds')
    require(not a.preview or (min(a.preview)>=0 and max(a.preview)<len(rows)),'tick')
    require(timing['blinks'] or not a.pose,'unused closed pose')
    pending = {}
    if a.actor:
        z,key,job,_ = anchor(a.actor)
        require(job==actor,'different portrait')
    else:
        pending['actor'] = actor['steps']
    if a.pose:
        doc = manifest(a.pose/'pose.json')
        require(doc['keys_sha256']==key and doc['job']==pose
                and digest(a.pose/'closed.f32')==doc['sha256'],'different lids')
    elif timing['blinks']:
        pending['pose'] = pose['closed']['steps']
    if a.scene:
        require(manifest(a.scene/'scene.json')['spec']==shot,'different street')
        scene(a.scene,a.nex,key,z)
    else:
        pending['scene'] = shot['job']['steps']
    return dict(version='nex-night-study/1',nex=digest(a.nex),pending=pending,
                unet_steps=sum(pending.values()),fps=timing['fps'],score=digest(a.score),
                street=digest(a.street),frames=len(set(a.preview)) if a.preview else len(rows),
                preview=a.preview,render=a.render)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    for name in ('weights','actor','pose','scene','out'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--street',type=Path,default=HERE/'scenes/sol-midnight.json')
    p.add_argument('--score',type=Path,default=HERE/'performances/passage.json')
    p.add_argument('--wind',type=float,default=-.41)
    p.add_argument('--turn',type=float,default=2.5)
    p.add_argument('--side',type=int,choices=(-1,1),default=1)
    p.add_argument('--render',action='store_true')
    p.add_argument('--preview',nargs='+',type=int)
    a = p.parse_args()
    require(__debug__,'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    data = plan(a)
    print(json.dumps(data),flush=True)
    if not a.render:
        return
    require(a.weights and a.backend and a.out and not a.out.exists() and not a.out.is_symlink(),
            'render needs weights, backend and a new output directory')
    a.out.mkdir(parents=True,exist_ok=False)
    publish(a.out/'plan.json',data)
    def run(script,directory,*args):
        cmd = [sys.executable,'-B',HERE/script,'--nex',a.nex,'--backend',a.backend,
               '--weights',a.weights,'--out',a.out/directory,*args]
        subprocess.run(list(map(str,cmd)),check=True)
        return a.out/directory
    actor = a.actor or run('portrait_cast.py','actor','--job',HERE/'portraits/sol-1721.json')
    base = ['--actor',actor]
    lids = []
    if manifest(a.score)['blinks']:
        pose = a.pose or run('portrait_cast.py','pose',*base,'--job',HERE/'portraits/sol-lids.json')
        lids = ['--pose',pose]
    cut = a.scene or run('recast.py','scene',*base,'--spec',a.street)
    require(plan(a)==data,'plan changed during render')
    ticks = ['--preview',*a.preview] if a.preview else []
    run('nocturne_take.py','take',*base,*lids,'--scene',cut,'--score',a.score,'--wind',a.wind,
        '--side',a.side,'--turn',a.turn,'--render',*ticks)


if __name__=='__main__':
    main()
