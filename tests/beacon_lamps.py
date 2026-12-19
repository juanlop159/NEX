"""Flip only the lamp's horizontal coordinate on a frozen shot. Score the two eye regions separately."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beacon_measure import TURNS as PEAKS,m,obs,require,digest
from engine import CAST,compile_take,orbit as s
from lighting import Player
from mesh import content
from orbit_light import review


def shoot(a):
    a.replay,a.cast=True,CAST
    a.out.mkdir(exist_ok=False)
    prepare,tail=m.decoder(a.weights/'taesd_decoder.safetensors',a.backend)
    data={}
    for scene in ('station','pier','quay'):
        root=a.root/scene
        ref=m.manifest(root/'result.json')
        faces=obs(root/'obs.jsonl')
        take=ref['identity']['take']
        job=take['job']
        specs,rows,_=compile_take(a.nex,take)
        for role,spec in enumerate(specs):
            receipt,fields,_=s.actor_data(a,job,*spec)
            require(content(receipt)==ref['identity']['inputs'][role],'actor')
            actor=Player(a.nex,*fields,prepare)
            try:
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
            finally:
                actor.mesh.raster.close()
    m.publish(a.out/'lights.json',data)
    results=review(a.out)
    m.publish(a.out/'peaks.json',results)
    print(json.dumps({name:[r['dx'] for r in pair] for name,pair in results.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','nex','cache','weights','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['metal','cpu','cuda'],required=True)
    shoot(p.parse_args())
