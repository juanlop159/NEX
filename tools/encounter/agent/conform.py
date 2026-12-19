"""Replace just one performer's shots after examining an edge test. Keep the original take intact."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

from edge import contour, m, w, require


def run(a):
    start=time.monotonic()
    require(__debug__ and not a.out.is_symlink() and not a.out.exists(),'need a new destination')
    for folder in (a.take,a.edge,a.cache):
        require(not folder.is_symlink() and folder.resolve() not in a.out.resolve().parents,'separate directories')
    base=m.manifest(a.take/'result.json')
    edge=m.manifest(a.edge/'result.json')
    ident=base['identity']
    code=m.digest(Path(__file__))
    require(ident['mode']=='clean' and ident['mp4'] and ident['preview'] is None and
            ident['sources']==m.sources() and ident['nex']==edge['nex']==m.digest(a.nex) and
            edge['source']==m.digest(Path(__file__).with_name('edge.py')) and
            edge['backend']==ident['backend'] and edge['weights']==w.WEIGHTS,'different pipeline')
    a.replay,a.mode,a.backend,a.steps,a.mp4=True,'clean',ident['backend'],0,True
    job=ident['job']
    specs,cam,l,r,cue=m.compile_score(a.nex,job)
    role=edge['role']
    require(role in (1,2) and edge['job']==specs[role]['job'],'different direction')
    spec=specs[role]
    meta,(field,_,closed,_)=m.verified_plate(a,spec)
    info=meta['info']
    require(ident['inputs'][role]==m.content(meta) and meta['plate']==edge['parent']
            and edge['actor']==info['actor'],'different base plate')
    folder,assets=m.paths(a.cache,spec)
    from re import fullmatch
    stage=m.manifest(folder/'plate.json')['stages'][-2]['stage']
    require(fullmatch('[0-3]/(actor|refine)',stage),'stage name')
    with Image.open(assets/stage/'subject.png') as im:
        require(contour(np.asarray(im),info)==edge['support'],'different support')
    actor=w.pad(w.anchor(assets/stage)[0],info['offset'])
    from smile import load
    z=load(a.edge,'plate',edge)
    mask=w.pad(w.matte(a.nex,edge['support']),info['offset'])
    use=mask[...,0]==1
    require(w.fingerprint(mask)==edge['mask'] and int(use.sum())==edge['locked']
            and np.array_equal(z[use],actor[use]) and not (closed!=field)[~use].any(),'edge hold')
    require(len(base['frames'])==280 and m.manifest(a.take/'cue.json')==cue,'take length or cue')
    for k,f in enumerate(base['frames']):
        path=a.take/f'frame_{k:03d}.png'
        require(k==f['tick'] and f['role']==cam[k,1] and not path.is_symlink()
                and m.digest(path)==f['sha256'],'changed original frame')
    checks={f['tick']:f for f in edge['frames']}
    require(checks and all(cam[k,1]==role for k in checks),'missing preview')
    prepare,decode=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    models={role:m.Frame(meta,(z,mask,np.where(field!=closed,closed,z),None),prepare)}
    clock=(job,specs,cam,(None,l,r),cue)
    rain=m.shower(a.nex,280,.46) if job['rain'] else None
    a.out.mkdir(parents=True)
    frames=[]
    for k,f in enumerate(base['frames']):
        if f['role']==role:
            result=m.shot_frame(a,k,clock,models,rain,decode)
            if k in checks:
                require(result==checks[k],'preview mismatch')
        else:
            file=f'frame_{k:03d}.png'
            shutil.copyfile(a.take/file,a.out/file)
            require(m.digest(a.out/file)==f['sha256'],'other shot changed')
            result=f
        frames.append(result)
    output=m.finish(a,cue)
    require(output['audio']['stems']==base['audio']['stems'],'changed soundtrack')
    require(m.sources()==ident['sources'] and m.digest(Path(__file__))==code,'pipeline changed')
    m.publish(a.out/'result.json',dict(parent=m.digest(a.take/'result.json'),edge=m.digest(a.edge/'result.json'),
              source=code,role=role,frames=frames,nex=ident['nex'],backend=a.backend,unet=0,
              seconds=time.monotonic()-start,rss=m.rss(),**output))
    print('changed role',role,'shots',sum(int(f['role']==role) for f in frames),'frames',round(time.monotonic()-start,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('take','edge','out','cache','nex','weights'):
        p.add_argument('--'+name,type=Path,required=True)
    os.environ['NEX_NO_UPDATE']='1'
    run(p.parse_args())
