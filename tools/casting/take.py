"""A text-only, single adult screen test. Plan by default. No downloads."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from fit import HERE, NEURAL, Reject
from casting_prompt import candidate
from production import PLACES
from shoot import timeline, render
from stages import prepare
from depth_keys import publish, rss
from film import sources as film_sources
from portrait_cast import manifest
from render import digest
from worker import require, parse_job


def sources():
    own = [p for p in HERE.iterdir() if p.suffix in ('.py','.nex','.json')]
    shared = [NEURAL/name for name in ('performances/arrival.json','articulation.py','depth_keys.py',
              'depth_take.py','worker.py','render.py','continuity.nex','sample.nex','eyepose.py','parallax.py')]
    return {**{'stage/'+k:v for k,v in film_sources().items()},
            **{str(p.relative_to(HERE.parent)):digest(p) for p in own+shared}}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('subject', help='sample name, or a short description of a fictional adult in English')
    p.add_argument('--place')
    p.add_argument('--seed', type=int)
    p.add_argument('--attempts', type=int, choices=range(1,5), default=4)
    p.add_argument('--blink', type=int, choices=range(1,5), default=2)
    p.add_argument('--setting', type=int, choices=range(3), default=1)
    p.add_argument('--wardrobe', action='store_true', help='experimental. Release shoulders if hue missed')
    p.add_argument('--rain', action='store_true')
    p.add_argument('--turn', type=float, default=2.5)
    p.add_argument('--side', type=int, choices=(-1,1), default=1)
    p.add_argument('--voice', type=int, choices=(1,2,5), default=5, help='lead instrument')
    p.add_argument('--baseline', action='store_true', help='previous corneal reflections')
    p.add_argument('--nex', type=Path, required=True)
    p.add_argument('--backend', choices=('cpu','metal','cuda'))
    for name in ('assets','weights','out'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--render', action='store_true')
    p.add_argument('--replay', action='store_true', help='fail if any diffusion is required')
    p.add_argument('--mp4', action='store_true')
    p.add_argument('--preview', nargs='+', type=int, help='PNG only. Frame numbers from 0 to 159')
    a = p.parse_args(argv)
    samples = {k:(s,t) for k,s,t in manifest(HERE/'sample.json')}
    seed, a.text = samples.get(a.subject, (None,a.subject))
    a.seed = seed if a.seed is None else a.seed
    a.place = PLACES.get(a.subject) if a.place is None else a.place
    a.keep = not a.wardrobe
    a.log = []
    for i in range(a.attempts):
        parse_job(candidate(a.text,a.seed,i))
    require(a.place and 2<=len(a.place.strip())<=64 and a.place.isascii() and a.place.isprintable()
            and not set('<>&').intersection(a.place), 'short English location needed')
    require(0<=a.turn<=2.5, 'turn range 0..2.5')
    require(not a.preview or (not a.mp4 and min(a.preview)>=0 and max(a.preview)<160), 'preview range or MP4')
    return a


def execute(a):
    require(__debug__, 'enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    start = time.monotonic()
    src, binary = sources(), digest(a.nex)
    clock = timeline(a)
    plan = dict(version='nex-cast/1', subject=a.text, seed=a.seed, place=a.place, attempts=a.attempts,
                blink=a.blink, setting=a.setting, wardrobe=a.wardrobe, baseline=a.baseline,
                rain=a.rain, side=a.side, turn=a.turn, voice=a.voice, fps=20, preview=a.preview,
                frames=len(set(a.preview)) if a.preview else 160, backend=a.backend,
                max_unet=0 if a.replay else a.attempts*33+38)
    print(json.dumps(plan),flush=True)
    if not a.render:
        return
    require(a.backend and a.weights and a.assets and a.out, 'backend, weights, assets and out needed')
    require(not a.out.exists() and not a.out.is_symlink() and not a.assets.is_symlink()
            and a.out.resolve()!=a.assets.resolve() and a.out.resolve() not in a.assets.resolve().parents,
            'new output and independent stage folder required')
    require(not a.mp4 or shutil.which('ffmpeg'), 'ffmpeg missing')
    require(not a.replay or a.assets.is_dir(), 'existing replay assets required')
    a.out.mkdir(parents=True)
    record = dict(plan=plan, stages=a.log, sources=src, nex=binary)
    try:
        production, target = prepare(a)
        publish(a.out/'production.json', production)
        print('wardrobe', production['wardrobe_after'], flush=True)
        result = render(a, production, target, clock)
        require(src==sources() and binary==digest(a.nex), 'source changed during take')
        record.update(production=digest(a.out/'production.json'), **result)
    except Reject as error:
        publish(a.out/'rejected.json', dict(record, error=str(error)))
        raise
    record.update(seconds=time.monotonic()-start, rss_bytes=rss(),
                  unet=sum(s['unet'] for s in a.log if not s['cached']))
    publish(a.out/'take.json', record)
    print('seconds',round(record['seconds'],2),'new U-Net steps',record['unet'])


if __name__=='__main__':
    try:
        execute(arguments())
    except ValueError as error:
        raise SystemExit(str(error))
