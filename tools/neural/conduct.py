"""Plan, export or run a bilingual preset on a configured NEX host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

from attention import score,validate
from depth_keys import publish
from portrait_cast import manifest
from render import HERE,digest,vector
from worker import require

CHANNELS = ('eye_yaw_deg','eye_pitch_deg','brow','left_corner','right_corner',
            'lower_lid','cheek','head_yaw_deg','blink','breath')
LIDS = {'iris':HERE/'stages/blink.json','sienna':HERE/'portraits/sienna-rest.json',
        'cedar':HERE/'portraits/cedar-sleep.json'}


def compile_line(nex,line):
    require(type(line) is str and line.isprintable() and 0<len(line)<=100,'one printable direction required')
    text = unicodedata.normalize('NFC',line).strip().lower().removesuffix('.')
    with tempfile.TemporaryDirectory(prefix='nex-direct-') as tmp:
        (Path(tmp)/'line.txt').write_text(text,encoding='utf-8')
        p = subprocess.run([str(nex.resolve()),'run',str(HERE/'conduct.nex')],cwd=tmp,
                           capture_output=True,timeout=15,env=dict(os.environ,NEX_NO_UPDATE='1'))
    require(p.returncode==0,'try "Iris mira alrededor y sonríe" or "Cedar looks around"')
    indices = vector(p.stdout.strip(),2)
    require(all(x in (0,1,2) for x in indices),'bad direction')
    actor = ('iris','sienna','cedar')[int(indices[0])]
    name = ('return','fixed','glance')[int(indices[1])]
    return actor,name


def expand(nex,scene):
    rows = score(nex,scene)
    return dict(version='nex-controls/1',channels=list(CHANNELS),score=scene,
                clock_sha256=digest(HERE/'attention.nex'),rows=rows.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('line')
    p.add_argument('--nex',type=Path,required=True)
    for key in ('export','weights','actor','pose','out'):
        p.add_argument('--'+key,type=Path)
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    p.add_argument('--render',action='store_true')
    p.add_argument('--right-first',action='store_true')
    p.add_argument('--preview',type=int,nargs='+')
    a = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    try:
        name,mode = compile_line(a.nex,a.line)
        rig_file = HERE/'portraits'/(name+'-rig.json')
        rig = manifest(rig_file)
        validate(rig)
        scene = manifest(HERE/'performances'/(mode+'.json'))
        if a.right_first:
            require(mode!='fixed','a smile alone has no gaze target')
            for cue in scene['cues']:
                for key in (4,8):
                    cue[key]=-cue[key]
        data = expand(a.nex,scene)
        n = len(data['rows'])
        needs = bool(scene['blinks'])
        require(not a.pose or (a.actor and needs),'pose requires a matching actor and blinks')
        require(not a.preview or (a.render and min(a.preview)>=0 and max(a.preview)<n),'invalid preview')
        require(not a.export or not (a.export.exists() or a.export.is_symlink()),'use a new export path')
        if a.render:
            require(a.out and a.weights and a.backend,'render requires out, backend and weights')
            require(not (a.out.exists() or a.out.is_symlink()),'output already exists')
            require(not a.export or a.out.resolve() not in [a.export.resolve(),*a.export.resolve().parents],
                    'keep the export outside the new render directory')
        calls = (0 if a.actor else rig['job']['steps']) + (
            manifest(LIDS[name])['closed']['steps'] if needs and not a.pose else 0)
        print(json.dumps(dict(actor=name,score=mode,frames=n,fps=scene['fps'],unet_steps=calls,
                   right_first=a.right_first,preview=a.preview,render=a.render)),flush=True)
        if a.export:
            publish(a.export,data)
        if not a.render:
            return
    except (ValueError,OSError) as exc:
        p.error(str(exc))
    a.out.mkdir(parents=True)
    publish(a.out/'score.json',scene)
    publish(a.out/'job.json',rig['job'])
    actor = a.actor or a.out/'actor'
    pose = a.pose or a.out/'lids'
    def run(script,*args):
        subprocess.run([sys.executable,'-B',str(HERE/script),'--weights',str(a.weights),
                        '--backend',a.backend,'--nex',str(a.nex),*map(str,args)],check=True,
                       env=dict(os.environ,NEX_NO_UPDATE='1'))
    if not a.actor:
        run('portrait_cast.py','--job',a.out/'job.json','--out',actor)
    if needs and not a.pose:
        run('portrait_cast.py','--actor',actor,'--job',LIDS[name],'--out',pose)
    run('portrait_take.py','--render','--rig',rig_file,'--actor',actor,'--score',a.out/'score.json',
        '--out',a.out/'result',*(['--pose',pose] if needs else []),
        *(['--preview',*a.preview] if a.preview else []))


if __name__=='__main__':
    main()
