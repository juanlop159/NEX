"""Bounded composition retries, isolated model processes, immutable stage reuse."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from fit import HERE, NEURAL, Reject, boxes, fit, garment
from casting_prompt import candidate
from focus import sample
from production import lids, location
from depth_keys import load_key, publish
from direction import content
from eyepose import read
from nocturne_take import anchors
from portrait_cast import anchor, manifest
from recast import matte
from render import WEIGHTS, digest
from worker import require


def stage(a, path, script, spec=None, actor=None, *, plate=False):
    """Never overwrite an uncommitted directory or silently replace a cache."""
    require(not path.is_symlink() and not (path/'keys.json').exists(), 'linked or ambiguous stage')
    cached = path.exists()
    if not cached:
        require(not a.replay, 'missing stage in replay')
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory() as temp:
            cmd = [sys.executable, '-B', script, '--nex', a.nex, '--out', path,
                   '--weights', a.weights, '--backend', a.backend]
            if plate:
                require(script.name=='recast.py','plate requires a scene')
                cmd+=['--free']
            if actor:
                cmd += ['--actor', actor]
            if spec:
                file = Path(temp)/'job.json'
                publish(file, spec)
                cmd += ['--spec' if script.name=='recast.py' else '--job', file]
            subprocess.run(list(map(str, cmd)), check=True)
    name, stem = ('scene', 'scene') if script.name=='recast.py' else (
        ('pose', 'closed') if actor and spec else ('actor', 'subject'))
    file = path/(name+'.json')
    doc = manifest(file)
    require(not (path/(stem+'.png')).is_symlink(), 'linked image')
    require(doc['weights']==WEIGHTS and doc['backend']==a.backend, 'incompatible host')
    if name=='scene':
        require(doc['spec']==spec and doc['png']==digest(path/'scene.png'), 'scene changed')
        require(doc['free'] is plate, 'wrong background mode')
        # anchors or verified_target double-check latent integrity and sources.
    else:
        require(doc['version']==('nex-eyes/1' if name=='pose' else 'nex-actor/1')
                and doc['nex_sha256']==digest(a.nex) and doc['source_sha256']==digest(script)
                and doc['image_sha256']==digest(path/(stem+'.png')), 'different stage')
        load_key(path, dict(file=stem+'.f32', sha256=doc['sha256']))
        if spec is not None:
            require(doc['job']==spec and 'focus' not in doc and
                    doc['keys_sha256']==(anchor(actor)[1] if actor else None), 'different job')
        else:
            _, parent, job, _ = anchor(actor)
            obs = boxes(actor/'subject.png')
            region, _ = sample(a.nex, actor, obs['face'])
            require(doc['job']==job and doc['focus']==dict(parent=parent, boxes=obs, crop=region,
                    start=7, program=digest(HERE/'focus.nex')), 'different crop')
    a.log.append(dict(stage=str(path.relative_to(a.assets)), cached=cached, receipt=digest(file),
                      image=digest(path/(stem+'.png')), unet=doc['unet'],
                      seconds=doc.get('seconds',doc.get('elapsed_s')), rss_bytes=doc['rss_bytes']))


def cast(a):
    for i in range(a.attempts):
        task = candidate(a.text, a.seed, i)
        root = a.assets/str(i)
        subject = root/'actor'
        require(not root.is_symlink(), 'linked candidate')
        stage(a, subject, NEURAL/'portrait_cast.py', task)
        try:
            face = boxes(subject/'subject.png')
            x,y,w,_ = face['face']
            if w<=222 and 82<=x<=430 and 80<=y<=426:
                subject = root/'refine'
                stage(a, subject, HERE/'focus.py', actor=root/'actor')
                face = boxes(subject/'subject.png')
            result = fit(a.nex, subject/'subject.png', task, a.text, face)
            return subject, result
        except Reject as error:
            a.log[-1]['rejected'] = str(error)
            print('candidate', i, str(error), flush=True)
    raise Reject('no supported composition within budget')


def prepare(a):
    actor, fitted = cast(a)
    pose = lids(fitted['rig'], a.text, a.blink)
    spec = location(fitted, a.text, a.place, a.seed+700, a.keep, a.setting)
    with TemporaryDirectory() as temp:
        item = Path(temp)/'pose.json'
        publish(item, pose)
        read(item)
    matte(a.nex, spec)
    inputs = SimpleNamespace(actor=actor, nex=a.nex,
        pose=a.assets/('lids-'+content(pose)[:16]),
        scene=a.assets/('place-'+content(spec)[:16]))
    stage(a, inputs.pose, NEURAL/'portrait_cast.py', pose, actor)
    stage(a, inputs.scene, NEURAL/'recast.py', spec, actor)
    target = anchors(inputs, fitted['rig'], fitted['style'])
    coat = garment(inputs.scene/'scene.png', fitted['rig'], a.text)
    return dict(fit=fitted, pose=pose, scene=spec, wardrobe_after=coat), target
