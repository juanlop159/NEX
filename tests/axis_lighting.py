"""Hold the pose and camera at frame 158. Transplant only existing illumination and pupil cues."""
import argparse
import json
from pathlib import Path

from axis_check import timeline
from direct import m,orbit,Performer,digest,content,require,sources
from orbit_measure import match,obs,patch,picture,reference,face_data

LIGHTS=(40,61,132,158,217)
SCENES=('station','crossing','pier','reply')


def render(a):
    a.replay=True
    a.out.mkdir(exist_ok=False)
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    for name in SCENES:
        doc=m.manifest(a.root/name/'result.json')
        ident=doc['identity']
        require(ident['sources']==sources() and ident['backend']==a.backend
                and ident['nex']==digest(a.nex),'changed executor')
        job=ident['job']
        specs,rows,_=timeline(a.nex,job,ident['performance'])
        require(rows[158,0]==0,'first role')
        receipt,fields,steps=orbit.actor_data(a,job,*specs[0])
        require(content(receipt)==ident['inputs'][0] and not steps,'changed subject')
        actor=Performer(a.nex,*fields,prepare)
        folder=a.out/name
        folder.mkdir()
        try:
            for light in LIGHTS:
                trial=rows.copy()
                trial[light]=rows[158]
                trial[light,16:21]=rows[light,16:21]
                orbit.save_frame(folder,light,{0:actor},trial,'live',tail)
            require(digest(picture(folder,158))==digest(picture(a.root/name,158)),'control mismatch')
        finally:
            actor.mesh.raster.close()


def measure(root,out):
    refs={name:reference(name) for name in ('nai','eli','luz')}
    totals={}
    for name in SCENES:
        actor=m.manifest(root/name/'result.json')['identity']['job']['pair'][0]
        folder=out/name
        faces=obs(folder/'obs.jsonl')
        require(sorted(faces)==list(LIGHTS) and digest(picture(folder,158))==digest(picture(root/name,158)),
                'control mismatch')
        row=totals[name]={}
        for k in LIGHTS:
            f=faces[k]
            if f is None:
                row[str(k)]=dict(actor=actor,best=None)
                continue
            raw=patch(picture(folder,k),f)
            scores={n:float(match(ref,raw)) for n,ref in refs.items()}
            row[str(k)]=dict(actor=actor,best=max(scores,key=scores.get),scores=scores,
                             measurements=face_data(f).tolist())
    return totals


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','root','out','cache','weights'):
        p.add_argument('--'+key,type=Path,required=key in ('root','out'))
    p.add_argument('--backend',choices=('metal','cpu'))
    a=p.parse_args()
    if a.nex:
        require(a.backend and a.cache and a.weights,'supply the original executor and states')
        render(a)
    else:
        print(json.dumps(measure(a.root,a.out),indent=2,allow_nan=False))
