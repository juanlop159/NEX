"""Independent binocular geometry, facial landmarks, texture, edit and platform checks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/orbit'))
import scene_turn as s
from mesh import m,require,digest
from encounter_measure import obs,face_data,features,patch,match
from duet_measure import reference,picture

PEAKS=(61,132,158,217)
SAMPLES=(40,*PEAKS,250)
SCENES={'station':('front','rigid','geometry'),'pier':('still','fixed','plain'),
        'hold':('front','rigid','geometry')}
POINTS=('leftEye','rightEye','nose','outerLips')


def check_rays(rows):
    err=[]
    for r in rows:
        c,b=np.cos(np.deg2rad(r[1])),np.sin(np.deg2rad(r[1]))
        rot=np.array([[c,0,b],[0,1,0],[-b,0,c]])
        for side,v in zip((-.5,.5),(r[5:8],r[8:11])):
            d=r[2:5]-rot@[side,0,.94]
            direction=rot@v
            require(d@direction>0,'target behind eye')
            err.append(float(np.linalg.norm(np.cross(d,direction))))
    require(max(err)<1e-9,'missed target')
    return max(err)


def offsets(f):
    def x(key):
        return np.mean(f[key],axis=0)[0]*704
    return np.array([x(side+'Pupil')-x(side+'Eye') for side in ('left','right')])


def stats(root,scene,rows,ext):
    folder=root/scene
    doc=m.manifest(folder/'result.json')
    job=doc['identity']['job']
    faces=obs(folder/(ext+'.jsonl'))
    require(sorted(faces)==list(range(280)),'missing observation')
    data={k:face_data(f) for k,f in faces.items() if f}
    stats=dict(missing=sorted(set(faces)-set(data)),blinks={},poses={},max_jump_px={})
    for name in POINTS:
        pos={k:np.mean(f[name],axis=0)*[704,396] for k,f in faces.items() if f}
        d={k:float(np.linalg.norm(pos[k]-pos[k-1])) for k in pos if k-1 in pos and k not in job['cuts']}
        if d:
            tick=max(d,key=d.get)
            stats['max_jump_px'][name]=[tick,d[tick]]
    for k in np.flatnonzero(rows[:,11]==1):
        near=[data[t][2:] for t in [k-4,k-3,k+4,k+5] if t in data and rows[k,26]==rows[t,26]]
        stats['blinks'][str(k)]=(data[k][2:]/np.median(near,axis=0)).tolist() if k in data and len(near)>=3 else None
    if ext=='decoded':
        return stats
    straight,fixed,geometry=SCENES[scene]
    base=obs(root/straight/'obs.jsonl')
    rigid=obs(root/fixed/'obs.jsonl')
    refs={name:reference(name) for name in ('nai','eli','luz')}
    for k in (SAMPLES if scene!='hold' else (250,)):
        if k not in data:
            continue
        f=faces[k]
        actor=job['pair'][int(rows[k,0])]
        path=picture(folder,k)
        test=patch(path,f)
        scores={name:match(ref,test) for name,ref in refs.items()}
        pose=dict(actor=actor,texture=scores,best=max(scores,key=scores.get),**features(path,f))
        if k in PEAKS:
            if base[k]:
                pose['vs_frontal']=(data[k]-face_data(base[k])).tolist()
            if rigid[k] and all(v.get(eye+'Pupil') for v in (f,rigid[k]) for eye in ('left','right')):
                pose['pupil_dx_px']=(offsets(f)-offsets(rigid[k])).tolist()
            a,b=[np.asarray(Image.open(picture(x,k)),dtype='i2') for x in (folder,root/geometry)]
            pose['changed_pixels']=int((a!=b).any(axis=2).sum())
            pose['mae']=float(np.abs(a-b).mean())
        stats['poses'][str(k)]=pose
    return stats


def study(root,nex):
    results={}
    for scene in SCENES:
        job=m.manifest(root/scene/'result.json')['identity']['job']
        rows=s.clock(nex,job)
        results[scene]=dict(ray_error=check_rays(rows),yaw=[rows[:,1].min(),rows[:,1].max()],
                            **{ext:stats(root,scene,rows,ext) for ext in ('obs','decoded')})
    return results


def decode(path):
    cmd=['ffmpeg','-nostdin','-loglevel','error','-i',str(path/'film.mp4')]
    lines=subprocess.check_output(cmd+['-an','-f','framehash','-hash','sha256','-']).decode().splitlines()
    video=[line.split(',')[-1].strip() for line in lines if not line.startswith('#')]
    pcm=subprocess.check_output(cmd+['-vn','-c:a','pcm_s16le','-f','s16le','-'])
    return video,np.frombuffer(pcm,dtype='<i2').reshape(-1,2)


def first_sample(a,b):
    return int(np.flatnonzero((a!=b).any(axis=1))[0])


def av(root):
    (a,x),(b,y)=[decode(root/scene) for scene in ('station','hold')]
    require(len(a)==len(b)==280 and len(x)==len(y)>=672000,'incomplete decode')
    return dict(changed=[k for k in range(280) if a[k]!=b[k]],first_aac=first_sample(x,y),samples=len(x))


def compare(root,cpu):
    original=m.manifest(root/'station/result.json')
    alt=m.manifest(root/'hold/result.json')
    replay=m.manifest(cpu/'cpu.json')
    require(len(replay['frames'])==len(original['frames'])==280,'frame count')
    diff=[]
    for k,(a,b) in enumerate(zip(original['frames'],replay['frames'])):
        files=[picture(d,k) for d in (root/'station',cpu)]
        require([digest(f) for f in files]==[a['sha256'],b['sha256']],'image digest')
        images=[np.asarray(Image.open(f),dtype='i2') for f in files]
        require(images[0].shape==images[1].shape==(396,704,3),'shape')
        d=np.abs(images[0]-images[1])
        diff.append([int(d.max()),int(d.sum()),int(np.count_nonzero(d))])
    pcm=[]
    for scene,doc in [('station',original),('hold',alt)]:
        path=root/scene/'resonance.wav'
        require(digest(path)==doc['audio']['stems']['resonance'],'mix')
        with wave.open(str(path),'rb') as f:
            require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,2,48000,672000),'format')
            pcm.append(np.frombuffer(f.readframes(672000),dtype='<i2').reshape(-1,2))
    return dict(decoded=av(root),first_pcm=first_sample(*pcm),cpu_ticks=diff,
                identical_stems=original['audio']['stems']==replay['audio']['stems'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    job=p.add_mutually_exclusive_group(required=True)
    job.add_argument('--nex',type=Path)
    job.add_argument('--cpu',type=Path)
    a=p.parse_args()
    result=compare(a.root,a.cpu) if a.cpu else study(a.root,a.nex)
    print(json.dumps(result,allow_nan=False,indent=2))
