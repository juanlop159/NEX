"""Expand one controlled ES/EN direction. Dry run by default. Never fetch models."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

from depth_keys import publish,read_spec
from expression import specification,trajectory
from parallax import validate
from render import HERE,vector
from worker import require


def compile_line(nex,line,short=False):
    require(type(line) is str and 1<=len(line)<=128 and line.isprintable(),'one short, printable direction required')
    text = unicodedata.normalize('NFC',line).lower().strip().removesuffix('.')
    with tempfile.TemporaryDirectory(prefix='nex-direction-') as tmp:
        (Path(tmp)/'line.txt').write_text(text,encoding='utf-8')
        run = subprocess.run([str(nex.resolve()),'run',str(HERE/'perform.nex'),str(int(short))],
                             cwd=tmp,env=dict(os.environ,NEX_NO_UPDATE='1'),capture_output=True,timeout=30)
    require(run.returncode==0,'unsupported direction, try "Iris sonríe al final" or "Sienna smiles slightly"')
    actor,late,gain = vector(run.stdout.strip(),3)
    require(actor in (0,1) and late in (0,1) and gain in (.6,1.),'bad direction output')
    name = 'iris-cpu' if short else ('iris' if not actor else 'sienna')
    shot = read_spec(HERE/'shots'/(name+'.json'))
    s,_ = specification(HERE/'expressions'/(name+'.json'),shot)
    a,b,c,d = s['ticks']
    horizon = shot['fps']*shot['seconds']
    offset = (horizon-(d-a) if late else 0)-a
    s['ticks'] = [v+offset for v in (a,b,c,d)]
    for f in ('lift','spread'):
        s[f] = round(float(s[f]*gain),6)
    _,controls = trajectory(nex,shot,s)
    return name,shot,s,len(controls)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('direction')
    for k in ('nex','out','weights','prepared','steady'):
        p.add_argument('--'+k,type=Path,required=k=='nex')
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    for k in ('short','refine','render'):
        p.add_argument('--'+k,action='store_true')
    a = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    try:
        name,shot,s,count = compile_line(a.nex,a.direction,a.short)
        if a.steady and not a.prepared:
            p.error('--steady requires --prepared')
        if a.prepared:
            file = a.prepared/'keys'/'keys.json'
            require(file.stat().st_size<2**20,'oversized checkpoint')
            info = json.loads(file.read_bytes())['identity']
            require(info['job']==shot,'prepared portrait differs from the selected actor or clock')
            require(a.backend is None or info['backend']==a.backend,'different backend')
            take = a.prepared/'render'
            require((take/'clean').is_dir() and (take/'opacity').is_dir(),'need the original --plates')
    except (ValueError,OSError,KeyError) as e:
        p.error(str(e))
    duration = s['ticks'][3]-s['ticks'][0]
    plan = dict(shot=name,frames=count,fps=shot['fps'],ticks=s['ticks'],lift=s['lift'],spread=s['spread'],
                neutral_unet=0 if a.prepared else validate(shot),
                added_unet=(duration//2-1)*s['steps'] if a.refine else 0,
                gesture_decodes=duration,refine=a.refine,prepared=bool(a.prepared))
    print(json.dumps(plan,sort_keys=True),flush=True)
    if not a.render:
        return
    if not a.weights or not a.out or (not a.prepared and not a.backend):
        p.error('render requires --weights and --out plus --backend for new shots')
    if a.out.exists() or a.out.is_symlink():
        p.error('choose a fresh output folder')
    def run(script,*args):
        subprocess.run([sys.executable,'-B',str(HERE/script),'--weights',str(a.weights),
                       '--nex',str(a.nex),*map(str,args)],check=True)
    a.out.mkdir(parents=True)
    publish(a.out/'plan.json',plan)
    publish(a.out/'spec.json',s)
    folder = a.prepared or a.out/'base'
    if not a.prepared:
        run('shot.py','--shot',name,'--backend',a.backend,'--render','--plates','--out',folder)
    common = ['--keys',folder/'keys','--spec',a.out/'spec.json']
    if a.refine:
        run('expression_keys.py',*common,'--out',a.out/'poses')
    run('expression_take.py',*common,'--take',folder/'render','--out',a.out/'result',
        *(['--source',a.steady] if a.steady else []),
        *(['--poses',a.out/'poses'] if a.refine else ['--geometry-only']))


if __name__=='__main__':
    main()
