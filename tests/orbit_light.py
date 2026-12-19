"""Flip only the lamp's horizontal coordinate on a frozen shot. Score the two eye regions separately."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageFilter

from orbit_measure import s,m,obs,PEAKS,require,digest
from mesh import content


def peak(pixels,x,y):
    # A local high-pass maximum is a candidate reflection. White sclera,
    # eyelids and highlights baked into the model can win as well.
    im=Image.fromarray(pixels).convert('L')
    luma=np.array(im,dtype='f')
    contrast=luma-np.asarray(im.filter(ImageFilter.GaussianBlur(1.75)),dtype='f')
    v,u=np.indices(contrast.shape)
    region=((u-x)/13)**2+((v-y)/8)**2<=1
    score=np.where(region,contrast,-np.inf)
    j,i=np.unravel_index(np.argmax(score),score.shape)
    return [int(i),int(j),int(contrast[j,i]),int(luma[j,i])]


def review(root):
    data=m.manifest(root/'lights.json')
    result={}
    for name,record in data.items():
        crops=[]
        for suffix in ('west','east'):
            file=root/(name+'_'+suffix+'.png')
            require(digest(file)==record[suffix],'lamp crop changed')
            with Image.open(file) as im:
                require(im.size==(192,64),'eye strip dimensions')
                crops.append(np.array(im))
        result[name]=[]
        for x,y in record['pupils']:
            p,q=[peak(img,x,y) for img in crops]
            result[name].append(dict(west=p,east=q,dx=q[0]-p[0]))
    return result


def shoot(a):
    a.replay,a.cast=True,None
    a.out.mkdir(exist_ok=False)
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    data={}
    for scene in ('station','pier'):
        root=s.HERE/'study'/scene
        ref=m.manifest(root/'result.json')
        faces=obs(root/'obs.jsonl')
        job=ref['identity']['job']
        specs,rows,_=s.compile_job(a.nex,job)
        for role,spec in enumerate(specs):
            receipt,fields,_=s.actor_data(a,job,*spec)
            require(content(receipt)==ref['identity']['inputs'][role],'actor')
            actor=s.Actor(*fields,prepare)
            for k in PEAKS:
                row=rows[k]
                if int(row[0])!=role:
                    continue
                name=scene+'_'+str(k)
                pupils=np.array([faces[k][side+'Pupil'][0] for side in ('left','right')])*[704,396]
                x,y=np.rint(pupils.mean(axis=0)).astype(int)-[96,32]
                require(x>=0 and y>=0 and x+192<=704 and y+64<=396,'crop')
                entry=dict(origin=[int(x),int(y)],pupils=(pupils-[x,y]).tolist())
                for suffix,lamp in [('west',-1.16),('east',1.16)]:
                    controls=row.copy()
                    controls[16]=lamp
                    rgb,_=actor.draw(controls,'live',tail)
                    file=a.out/(name+'_'+suffix+'.png')
                    Image.fromarray(rgb[y:y+64,x:x+192]).save(file)
                    entry[suffix]=digest(file)
                data[name]=entry
    m.publish(a.out/'lights.json',data)
    results=review(a.out)
    m.publish(a.out/'peaks.json',results)
    print(json.dumps({name:[r['dx'] for r in pair] for name,pair in results.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','cache','weights','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    shoot(p.parse_args())
