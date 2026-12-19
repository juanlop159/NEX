"""Precompute private scene states. Check original model, actor and plate before use."""
from types import SimpleNamespace
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from wide import HERE, WEIGHTS, versions, setup, pad
from smile import aperture, load, task
from depth_keys import publish
from portrait_cast import manifest
from direction import content
from recast import fingerprint
from render import digest
from worker import require


def paths(cache,spec):
    plate=cache/('plate-'+content(spec)[:20])
    name=spec['role']['name'] if spec['role'] else 'location'
    return plate, cache/name


def response_path(cache,source):
    return cache/('mouth-'+content([source,634,12])[:20])


def verified_plate(a,spec):
    folder,assets=paths(a.cache,spec)
    require(not folder.is_symlink() and not assets.is_symlink(),'linked cache path')
    if not folder.exists():
        require(not a.replay,'missing plate in replay')
        with tempfile.TemporaryDirectory() as td:
            file=Path(td)/'spec.json'
            publish(file,spec)
            subprocess.run([sys.executable,'-B',HERE/'wide.py','--spec',file,'--assets',assets,
                            '--weights',a.weights,'--backend',a.backend,'--nex',a.nex,'--out',folder],check=True)
        a.steps+=manifest(folder/'plate.json')['unet']
    file=folder/'plate.json'
    record=manifest(file)
    require(record['version']=='nex-wide/1' and record['source']==versions() and
            record['spec']==spec and record['weights']==WEIGHTS and record['nex']==digest(a.nex)
            and record['backend']==a.backend,'stale plate')
    verifier=SimpleNamespace(log=[],assets=assets,spec=spec,replay=True,backend=a.backend,nex=a.nex)
    info,actor,mask,closed=setup(verifier)
    require(info==record['info'] and record['mask']==fingerprint(mask) and
            [s['receipt'] for s in verifier.log]==[s['receipt'] for s in record['stages']], 'stage lineage')
    field=load(folder,'plate',record)
    locked=mask[...,0]==1
    require(record['locked']==int(locked.sum()) and np.array_equal(field[locked],actor[locked]),
            'actor interior changed')
    key=digest(file)
    if closed is not None:
        changed=closed!=actor
        require(not changed[~locked].any(),'closed pose changed outside face')
        closed=np.where(changed,closed,field)
    extra=mouth=None
    if a.mode=='neural' and closed is not None:
        dest=response_path(a.cache,key)
        require(not dest.is_symlink(),'linked response path')
        if not dest.exists():
            require(not a.replay,'missing response in replay')
            subprocess.run([sys.executable,'-B',HERE/'smile.py','--plate',folder,'--weights',a.weights,
                            '--nex',a.nex,'--seed','634','--start','12','--out',dest],check=True)
            a.steps+=4
        doc=manifest(dest/'smile.json')
        support=aperture(info['fit']['rig'])
        require(doc['version']=='nex-response/1' and doc['source']==digest(HERE/'smile.py') and
                doc['program']==digest(HERE/'lift.nex') and doc['parent']==key and
                doc['weights']==WEIGHTS and doc['backend']==a.backend and doc['nex']==record['nex']
                and doc['start']==12 and doc['job']==task(634) and doc['mask']==fingerprint(support),
                'stale mouth')
        mouth=load(dest,'smile',doc)
        require(not (mouth!=field)[pad(support,info['offset'])[...,0]==0].any(),'unlocked response')
        extra=digest(dest/'smile.json')
    return dict(info=info,plate=key,response=extra,locked=record['locked']), (field,mask,closed,mouth)
