"""Screen measurements, including the two actors after encoding. No rig input to the detector."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/duet'))
import scene as s
from plate import m, require, digest
from encounter_measure import eyes, face_data, patch, match

FILMS=('smile','doubt','jazz')
SAMPLES=(36,61,106,120)


def observed(path):
    found={}
    for line in path.read_text().splitlines():
        obj=json.loads(line)
        k=int(obj['file'][6:-4])
        require(k not in found and obj['file']==f'frame_{k:03d}.png','observation id')
        faces=obj['faces']
        found[k]=None
        if len(faces)==2 and all(f.get(key) for f in faces for key in
                ('leftEye','rightEye','nose','outerLips')):
            pair=sorted(faces,key=lambda f:f['leftEye'][0][0])
            if pair[0]['rightEye'][0][0]<.5<pair[1]['leftEye'][0][0]:
                found[k]=pair
    return found


def picture(path,tick):
    return path/f'frame_{tick:03d}.png'


def reference(name):
    base=ROOT/'tools/casting/study'
    actor={'nai':'0/refine','eli':'0/actor','luz':'3/actor'}[name]
    ref=json.loads((base/name/'keys.jsonl').read_text().splitlines()[0])['faces'][0]
    return patch(base/'stages'/name/actor/'subject.png',ref)


def stats(folder,control,ext):
    film=m.manifest(folder/'result.json')
    job=film['identity']['job']
    obs=observed(folder/(ext+'.jsonl'))
    require(sorted(obs)==[f['tick'] for f in film['frames']],'tick inventory')
    base=observed(control/'obs.jsonl')
    result=dict(missing=[k for k,v in obs.items() if v is None],people=[])
    refs=list(map(reference,job['pair']))
    for i,actor in enumerate(job['pair']):
        data={k:face_data(pair[i]) for k,pair in obs.items() if pair}
        actor_stats=dict(actor=actor,blinks={},poses={})
        for k in job['blinks'][i]:
            close=[data[t][2:] for t in [k-4,k-3,k+4,k+5] if t in data]
            if k in data and len(close)>=3:
                actor_stats['blinks'][str(k)]=(data[k][2:]/np.median(close,axis=0)).tolist()
        for t in SAMPLES:
            if t not in data or not base[t]:
                continue
            delta=data[t]-face_data(base[t][i])
            row=dict(change=delta.tolist())
            if ext=='obs':
                test=patch(picture(folder,t),obs[t][i])
                row['texture']=[match(ref,test) for ref in refs]
            actor_stats['poses'][str(t)]=row
        result['people'].append(actor_stats)
    return result


def split(a,b):
    d=np.abs(np.asarray(Image.open(a),dtype='i2')-np.asarray(Image.open(b),dtype='i2'))
    return d[:,:352],d[:,352:]


def acting(root):
    # Two exposures with identical camera, light, pose, gaze, focus and lip curves.
    # Select fixed rectangles in the lip-only control using its observed eye axis.
    a,b=root/'smile',root/'lips'
    baseline=observed(b/'obs.jsonl')
    response=observed(a/'obs.jsonl')
    out={}
    for k in SAMPLES:
        if not baseline[k] or not response[k]:
            continue
        parts=split(picture(a,k),picture(b,k))
        out[str(k)]=[]
        for i,pixels in enumerate(parts):
            f=baseline[k][i]
            delta=face_data(response[k][i])-face_data(f)
            y,x=np.indices(pixels.shape[:2])
            left,right=[e.mean(axis=0) for e in eyes(f,(704,396))]
            width=np.linalg.norm(right-left)
            u,v=(right-left)/width
            X,Y=x+i*352-(left[0]+right[0])/2,y-(left[1]+right[1])/2
            cx,cy=abs((X*u+Y*v)/width),(Y*u-X*v)/width
            eye=(abs(cx-.5)<.24)&(abs(cy)<.13)
            cheek=(abs(cx-.49)<.19)&(cy>.19)&(cy<.49)
            out[str(k)].append(dict(eye=float(pixels[eye].mean()),cheek=float(pixels[cheek].mean()),
                                     height=delta[2:].tolist()))
    return out


def measure(root):
    return dict(acting=acting(root),**{name+'_'+ext:stats(root/name,
        root/('clubstill' if name=='jazz' else 'still'),ext)
        for name in FILMS for ext in ('obs','decoded')})


def media(path):
    def ff(*args):
        return subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-i',str(path),*args,'-']).decode()
    pcm=ff('-vn','-c:a','pcm_s16le','-f','hash','-hash','sha256').strip()
    frames=[line.rsplit(',',1)[-1].strip() for line in
            ff('-an','-f','framehash','-hash','sha256').splitlines() if not line.startswith('#')]
    require(len(frames)==160,'video length')
    return dict(pcm=pcm,frames=frames)


def compare(root,cpu,states):
    movies=[m.manifest(root/name/'result.json') for name in FILMS]
    mac,alt=movies[:2]
    host=m.manifest(cpu/'cpu.json')
    require(host['input']==digest(states/'index.json') and mac['identity']==m.manifest(
            states/'index.json')['origin'],'transfer provenance')
    for k,v in host['audio']['stems'].items():
        require(v==mac['audio']['stems'][k]==digest(cpu/(k+'.wav'))==digest(root/'smile'/(k+'.wav')),
                'soundtrack mismatch')
    parity,edit=[],[]
    for k in range(160):
        orig,other,linux=[picture(path,k) for path in (root/'smile',root/'doubt',cpu)]
        for path,doc in zip((orig,other,linux),(mac,alt,host)):
            row=doc['frames'][k]
            require(row['tick']==k and digest(path)==row['sha256'],'frame digest')
        delta=np.concatenate(split(orig,linux),axis=1)
        parity.append([k,int(np.count_nonzero(delta)),int(delta.sum()),int(delta.max())])
        l,r=split(orig,other)
        edit.append([k,int(l.sum()),int(r.sum()),int(l.max()),int(r.max())])
    decoded=[media(root/name/'film.mp4') for name in FILMS]
    return dict(cpu=parity,edits=edit,mp4=decoded)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--cpu',type=Path)
    p.add_argument('--states',type=Path)
    a=p.parse_args()
    value=compare(a.root,a.cpu,a.states) if a.cpu and a.states else measure(a.root)
    print(json.dumps(value,sort_keys=True,indent=2,allow_nan=False))
