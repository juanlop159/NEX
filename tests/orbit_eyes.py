"""Repeat the rejected socket trials on the same ticks. Keep geometry changes out of the main rig."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from orbit_measure import PEAKS,s,m,match,patch,reference,offsets,digest,require
from mesh import Mesh,smooth,content

VARIANTS=('current','socket','globe','cornea')


def alter(mesh,variant):
    if variant=='current':
        return
    require(variant in VARIANTS,'eye experiment')
    for side,eye in zip((-.5,.5),mesh.rig['eyes']):
        arc=np.arcsin(side/mesh.width[88])
        anchor=np.interp(arc,(np.arange(321)-160)*.015,mesh.z[88])
        u,v=mesh.x-side,mesh.py[:,None]
        if variant=='socket':
            distance=np.hypot(u/.42,v/.29)
            reach=.84*smooth((1.08-distance)/.69)*smooth(mesh.z/.36)
            z=anchor-.42*u*u-.37*v*v-.12*side*u
        else:
            radius=1.14*eye[2]/mesh.scale
            d=np.hypot(u,v)/radius
            if variant=='globe':
                reach=smooth((1.18-d)/.67)*smooth(mesh.z/.36)
            else:
                cap=eye[3]/mesh.scale*np.maximum(0.,1-(u*mesh.scale/eye[2])**2)
                reach=smooth((cap+.032-abs(v))/.065)*smooth((1-d)/.41)*smooth(mesh.z/.36)
            z=anchor+radius*(np.sqrt(np.maximum(.025,1-d*d))-.86)
        mesh.z+=reach*(z-mesh.z)
    xu,xv=np.gradient(mesh.x)
    zu,zv=np.gradient(mesh.z)
    n=np.stack([-zv/56,zv*xu-xv*zu,xv/56],axis=2)
    mesh.norm=n/np.maximum(1e-9,np.linalg.norm(n,axis=2,keepdims=True))


def trial(a):
    a.replay,a.cast=True,None
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    a.out.mkdir(exist_ok=False)
    data={}
    for scene in ('station','pier'):
        film=m.manifest(s.HERE/'study'/scene/'result.json')
        job=film['identity']['job']
        specs,rows,_=s.compile_job(a.nex,job)
        rigid=s.clock(a.nex,job,False)
        for role,spec in enumerate(specs):
            doc,(old,*fields),_=s.actor_data(a,job,*spec)
            require(content(doc)==film['identity']['inputs'][role],'different views')
            for variant in VARIANTS:
                mesh=Mesh(a.nex,old.info)
                alter(mesh,variant)
                actor=s.Actor(mesh,*fields,prepare)
                for k in PEAKS:
                    if rows[k,0]!=role:
                        continue
                    for mode,controls in [('live',rows),('rigid',rigid)]:
                        pixels,_=actor.draw(controls[k],mode,tail)
                        name=f'{variant}_{scene}_{k}_{mode}.png'
                        path=a.out/name
                        Image.fromarray(pixels).save(path,compress_level=2)
                        if variant=='current' and mode=='live':
                            require(digest(path)==film['frames'][k]['sha256'],'different baseline')
                        data[name]=dict(actor=job['pair'][role],sha=digest(path))
    found=subprocess.check_output([a.observe,*[a.out/n for n in data]]).splitlines()
    require(len(found)==len(data),'missing results')
    for line in found:
        item=json.loads(line)
        faces=item['faces']
        data[item['file']]['face']=faces[0] if len(faces)==1 else None
    refs={name:reference(name) for name in ('nai','eli','luz')}
    for name,entry in data.items():
        if not name.endswith('live.png'):
            continue
        f=entry['face']
        control=data[name.replace('live','rigid')]['face']
        if f and control:
            test=patch(a.out/name,f)
            entry['textures']={actor:match(ref,test) for actor,ref in refs.items()}
            entry['delta']=(offsets(f)-offsets(control)).tolist()
    m.publish(a.out/'trials.json',data)
    for variant in VARIANTS:
        print(variant,totals(variant,data))


def totals(variant,data):
    hits=direct=0
    for name,rec in data.items():
        if name.startswith(variant+'_') and 'textures' in rec:
            scores=rec['textures']
            hits+=int(rec['actor']==max(scores,key=scores.get))
            sign=1 if int(name.split('_')[2]) in (61,158) else -1
            direct+=sum(d*sign>0 for d in rec['delta'])
    return hits,direct


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','out','nex','weights','observe'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    trial(p.parse_args())
