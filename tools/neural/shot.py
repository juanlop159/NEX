"""Plan or render a compact, bounded NEX portrait request in separate worker processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from depth_keys import read_spec,schedule
from parallax import inverse,plan,validate
from render import HERE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--shot',choices=['iris','sienna','iris-cpu'])
    src.add_argument('--job',type=Path)
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--backend',choices=('metal','cpu','cuda'))
    p.add_argument('--render',action='store_true')
    p.add_argument('--plates',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--until',type=int)
    p.add_argument('--stage',type=Path)
    a = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    job = a.job or HERE/'shots'/(a.shot+'.json')
    spec = read_spec(job)
    stage = a.stage
    if not stage and a.shot in ('iris','iris-cpu'):
        stage = HERE/'stages/orchard.json'
    shot = dict(spec)
    if stage is not None:
        if stage.stat().st_size>2048:
            p.error('oversized override')
        edit = json.loads(stage.read_bytes())
        if type(edit) is not dict or set(edit)-{'guide','object'}:
            p.error('stage only controls object and guide')
        shot.update(edit)
    calls = validate(shot)
    track = plan(a.nex,shot)
    for row in track:
        inverse(row,shot)
    count = len(schedule(shot))
    print(json.dumps(dict(frames=len(track),fps=shot['fps'],keys=count,unet=calls,
              predicted=len(track)-count+1,near_travel_px=round(track[-1]['near_x']-track[0]['near_x'],2),
              far_travel_px=round(track[-1]['far_x'],2))),flush=True)
    if not a.render:
        if a.resume or a.until is not None or a.plates:
            p.error('resume, until and plates require --render')
        return
    if not all([a.backend,a.weights,a.out]):
        p.error('render requires backend, weights and out')
    if a.until is not None and not 1<=a.until<=count:
        p.error('until is the absolute number of files to commit before stopping')
    keys,dest = a.out/'keys',a.out/'render'
    if a.out.is_symlink() or keys.is_symlink() or dest.exists() or (a.out.exists() and not a.resume):
        p.error('use a fresh destination or resume an unfinished job')
    if a.resume and not (keys/'keys.json').is_file():
        p.error('missing keys/keys.json')
    env = ['--weights',str(a.weights),'--nex',str(a.nex)]
    def run(tool,*args):
        subprocess.run([sys.executable,'-B',str(HERE/tool),*env,*args],check=True)
    run('depth_keys.py','--job',str(job),'--backend',a.backend,'--out',str(keys),
        *(['--resume'] if a.resume else []),*(['--until',str(a.until)] if a.until else []))
    if a.until is None:
        run('depth_take.py','--keys',str(keys),'--out',str(dest),*(['--plates'] if a.plates else []),
            *(['--stage',str(stage)] if stage else []))


if __name__=='__main__':
    main()
