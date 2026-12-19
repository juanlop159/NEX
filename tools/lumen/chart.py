"""Reconstruct a projected material chart from a verified Faro take. No external picture input."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'prism'))
from material import beacon,content,digest,require,orbit,parent,m
from assets import paths
from wide import versions,matte,fingerprint,pad,WEIGHTS
from mesh import Mesh
from lighting import Torso
from nocturne import full
from projector import camera,expression,eyes
from parallax import smooth
from PIL import Image


def control(nex,source):
    record=m.manifest(source/'result.json')
    d=record['identity']
    from casting import compile_scene
    person=None
    if 'casting' in d:
        person=d['casting']['person']
        require(d['casting']['script']==digest(HERE/'casting.py'),'casting implementation changed')
    require(set(d)-{'casting'}=={'take','nex','backend','inputs','sources','rows','audio','ticks'} and
            d['sources']==beacon.sources() and d['ticks']==list(range(280)),'expected a full Faro source')
    specs,rows,cue=compile_scene(nex,d['take'],person)
    require(content(rows.tolist())==d['rows'] and content(cue)==d['audio'],'scene drift, use --scene')
    require(len(record['frames'])==280 and len(d['inputs'])==len(specs)==2,'incomplete take')
    for i,f in enumerate(record['frames']):
        require(f['tick']==i and f['role']==rows[i,0] and f['yaw']==rows[i,1],'changed schedule')
    return record,specs,rows,cue


class Chart:
    def __init__(self,nex,cache,identity,specs,index):
        cv2.setNumThreads(1)
        spec,request=specs[index]
        role=spec['role']
        require(role['name']==identity['take']['job']['pair'][index],'cast mismatch')
        folder,_=paths(cache,spec)
        side=orbit.keypath(cache,spec,request)
        require(not side.is_symlink() and not folder.is_symlink(),'linked source')
        proof=m.manifest(side/'side.json')
        stamp=proof['identity']
        plate=m.manifest(folder/'plate.json')
        require(content(proof)==identity['inputs'][index] and stamp['request']==request and
                stamp['plate']==digest(folder/'plate.json') and plate['spec']==spec and
                stamp['nex']==plate['nex']==identity['nex'] and plate['weights']==stamp['weights']==WEIGHTS and
                plate['backend']==stamp['backend']==identity['backend'] and plate['source']==versions(),
                'different neural assets')
        self.identity=identity
        self.cache=cache
        self.spec=spec
        self.info=info=plate['info']
        stage,_=parent(cache,role,info)
        self.path=stage/'subject.png'
        require(not self.path.is_symlink(),'linked subject')
        with Image.open(self.path) as im:
            require(im.size==(512,512) and im.mode=='RGB','unexpected material')
            self.image=np.asarray(im)
        alpha=pad(matte(nex,info['support']),info['offset'])
        require(plate['mask']==fingerprint(alpha),'different actor shape')
        self.body=Torso(nex,Mesh(nex,info))
        self.rig=info['fit']['rig']
        self.endpoint=request['yaw']
        soft=cv2.GaussianBlur(full(full(alpha))[...,0],(0,0),6.)
        self.body.matte=np.stack([soft,np.gradient(soft,axis=1)*.5],axis=-1)
        self.role=index
        self.style=info['fit']['style']

    def close(self):
        self.body.raster.close()

    def sample(self,row):
        require(row[0]==self.role and 0<=row[1]/self.endpoint<=1,'unexpected pose')
        body=self.body
        body.row=row
        body.pose=row[32:]
        body.rays(*camera(row),row[1],self.endpoint)
        act=np.array([0,0,row[12],row[13],.93*row[13],row[14],row[14],row[1],row[11],row[15]],'f')
        u,v=body.uv.transpose(2,0,1)
        x,y,_,_,gate,_=expression(u,v,self.rig,act)
        return np.stack((u,v,x,y,gate,body.skin,body.dark),axis=-1).astype('f')
