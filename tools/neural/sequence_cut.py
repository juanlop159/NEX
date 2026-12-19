"""Plan or render the editable three-shot Sol study on an authorized execution host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from attention import score
from depth_keys import publish
from portrait_cast import anchor, manifest
from recast import matte, scene
from render import HERE, digest
from weather import binding
from worker import require


def plan(a):
    portraits = HERE/'portraits'
    actor = portraits/'sol-1721.json'
    pose = portraits/'sol-lids.json'
    rig = portraits/'sol-rig.json'
    style = portraits/'sol-style.json'
    calls = 0
    subject = None
    if a.actor:
        subject,parent,job,_ = anchor(a.actor)
        require(job==manifest(actor), 'different actor')
    else:
        calls += manifest(actor)['steps']
    if a.pose:
        d = manifest(a.pose/'pose.json')
        require(a.actor and d['keys_sha256']==parent and d['job']==manifest(pose) and
                d['sha256']==digest(a.pose/'closed.f32'), 'different pose')
    else:
        calls += manifest(pose)['closed']['steps']
    cuts = []
    for key,cue,wind,light in [('garden','window',.29,[-.53,-.42]),
                               ('port','departure',.94,[-.64,-.61]),
                               ('night','arrival',-.41,[.7,-.36])]:
        shift = [0,0]
        if key!='garden':
            setup = manifest(HERE/'scenes'/f'sol-{key}.json')
            matte(a.nex,setup)
            shift = setup['shift']
            source = getattr(a,key)
            if source:
                require(subject is not None and setup==manifest(source/'scene.json')['spec'],
                        'provide the matching actor and scene')
                scene(source,a.nex,parent,subject)
            else:
                calls += setup['job']['steps']
        binding(manifest(rig),manifest(style),shift)
        timing = manifest(HERE/'performances'/f'{cue}.json')
        n = len(score(a.nex,timing))
        require(not a.preview or (min(a.preview)>=0 and max(a.preview)<n), 'preview tick')
        cuts.append(dict(place=key,score=cue,frames=n,fps=timing['fps'],wind=wind,light=light))
    return dict(version='nex-three-cuts/1',cuts=cuts,unet_steps=calls,
                nex=digest(a.nex),preview=a.preview,render=a.render)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    for k in ('weights','actor','pose','port','night','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--render',action='store_true')
    p.add_argument('--preview',nargs='+',type=int)
    a = p.parse_args()
    require(__debug__, 'enable assertions')
    data = plan(a)
    print(json.dumps(data),flush=True)
    if not a.render:
        return
    require(a.backend and a.weights and a.out and not a.out.exists() and not a.out.is_symlink(),
            'render requires backend, checkpoints and a fresh directory')
    a.out.mkdir(parents=True)
    publish(a.out/'plan.json',data)

    def run(script,*args):
        subprocess.run([sys.executable,'-B',str(HERE/script),'--nex',str(a.nex),
                        '--backend',a.backend,'--weights',str(a.weights),*map(str,args)],
                       env=dict(os.environ,NEX_NO_UPDATE='1'),check=True)

    actor = a.actor or a.out/'actor'
    pose = a.pose or a.out/'pose'
    base = HERE/'portraits'
    if not a.actor:
        run('portrait_cast.py','--job',base/'sol-1721.json','--out',actor)
    if not a.pose:
        run('portrait_cast.py','--actor',actor,'--job',base/'sol-lids.json','--out',pose)
    receipts = {}
    for cut in data['cuts']:
        name = cut['place']
        extra = []
        if name!='garden':
            location = getattr(a,name) or a.out/('set-'+name)
            if not getattr(a,name):
                run('recast.py','--spec',HERE/'scenes'/f'sol-{name}.json',
                    '--actor',actor,'--out',location)
            extra = ['--scene',location]
        if a.preview:
            extra += ['--preview',*a.preview]
        run('continuity_take.py','--actor',actor,'--pose',pose,'--rig',base/'sol-rig.json',
            '--style',base/'sol-style.json','--out',a.out/name,'--wind',cut['wind'],
            '--light',*cut['light'],'--score',HERE/'performances'/(cut['score']+'.json'),*extra)
        receipts[name] = digest(a.out/name/'take.json')
    publish(a.out/'completed.json',dict(plan=digest(a.out/'plan.json'),receipts=receipts))


if __name__=='__main__':
    main()
