"""Independent screen measurements from saved landmarks and published frames."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'tools/encounter'))
import movie as m
from nocturne_review import match
from worker import require


def obs(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={}
    for row in rows:
        k=int(row['file'][6:-4])
        require(k not in result and row['file']==f'frame_{k:03d}.png','observation order')
        faces=row['faces']
        result[k]=faces[0] if len(faces)==1 and all(faces[0].get(key)
            for key in ('leftEye','rightEye','nose','outerLips')) else None
    return result


def eyes(face,size):
    return [np.array(face[k])*size for k in ('leftEye','rightEye')]


def face_data(face):
    size=(704,396)
    pair=eyes(face,size)
    a,b=[e.mean(0) for e in pair]
    span=np.linalg.norm(b-a)
    x=(b-a)/span
    y=np.array([-x[1],x[0]])
    nose=((np.array(face['nose'])*size).mean(0)-(a+b)/2)@x
    lips=np.array(face['outerLips'])*size
    h=lips@y
    lift=(h.max()+h.min()-h[(lips@x).argmin()]-h[(lips@x).argmax()])/2
    return np.array([nose,lift,*[np.ptp(e@y) for e in pair]])*100/span


def patch(file,face):
    # Use the same patches and search radius as nocturne_review on rectangular images.
    with Image.open(file) as im:
        a,b=[e.mean(0) for e in eyes(face,im.size)]
        dx,dy=(b-a)/96
        y,x=np.mgrid[0:70,-65:66]
        u,v=(a+b)*.5
        X,Y=u+dx*x-dy*y,v+dy*x+dx*y
        require(X.min()>=0 and X.max()<im.width-1 and Y.min()>=0 and Y.max()<im.height-1,'cheek crop')
        i,j=X.astype(int),Y.astype(int)
        gray=im.convert('L')
        raw=np.asarray(gray,dtype='f')-np.asarray(gray.filter(ImageFilter.GaussianBlur(1.8)),dtype='f')
        return ((raw[j,i]*(1-X+i)+raw[j,i+1]*(X-i))*(1-Y+j)
                +(raw[j+1,i]*(1-X+i)+raw[j+1,i+1]*(X-i))*(Y-j))


def features(file,face):
    # Local high frequency response inside the central 80% of the mouth box.
    with Image.open(file) as im:
        points=np.asarray(face['outerLips'])*im.size
        x,y=points.mean(0)
        w,h=np.ptp(points,axis=0)*[.4,.48]
        mono=np.asarray(im.convert('L'),dtype='f')
        roi=mono[round(y-h):round(y+h),round(x-w):round(x+w)]
        contrast=np.mean(np.hypot(*np.gradient(roi)))
        brightness=[]
        for eye in eyes(face,im.size):
            x,y=eye.mean(0)
            zone=mono[round(y)-9:round(y)+10,round(x)-16:round(x)+17]
            brightness.append(float(zone.mean()))
        return dict(mouth_gradient=float(contrast),eye_luma=brightness)


def measure(root,pier=False):
    cast=HERE/'tools/casting/study'
    references=[]
    actors=[('luz','3/actor'),('nai','0/refine')] if pier else [('nai','0/refine'),('eli','0/actor')]
    for name,stage in actors:
        face=json.loads((cast/name/'keys.jsonl').read_text().splitlines()[0])['faces'][0]
        references.append(patch(cast/'stages'/name/stage/'subject.png',face))
    neutral='pier_control' if pier else 'neutral'
    base=obs(root/neutral/'obs.jsonl')
    out={}
    folders=(neutral,'pier','final') if pier else (neutral,'alternative','reunion','goodbye')
    for folder in folders:
        film=root/folder
        doc=m.manifest(film/'result.json')
        original=m.manifest(root/'pier/result.json') if folder=='final' else doc
        blinks=sum(original['identity']['job']['blinks'],[])
        for ext in (['obs','decoded'] if len(doc['frames'])==280 else ['obs']):
            indexed=obs(film/(ext+'.jsonl'))
            require(set(indexed)=={f['tick'] for f in doc['frames']},'wrong frame count')
            results={i:face_data(f) for i,f in indexed.items() if f is not None}
            wanted=[f['tick'] for f in doc['frames'] if f['role']]
            stats=dict(missing=[i for i in wanted if i not in results],expected=len(wanted),
                       unexpected=[i for i in results if i not in wanted],samples={},lids={})
            if len(wanted)>10:
                for k in blinks:
                    around=[results[t][2:] for t in (k-4,k-3,k+4,k+5) if t in results]
                    if k in results and len(around)>=3:
                        stats['lids'][str(k)]=(results[k][2:]/np.median(around,axis=0)).tolist()
            for k in sorted(set(results)&set(base)):
                key=str(k)
                measured=results[k]
                change=measured-face_data(base[k])
                sample=dict(nose=float(measured[0]),lift=float(measured[1]),
                            change=change[:2].tolist())
                if ext=='obs':
                    file=film/f'frame_{k:03d}.png'
                    test=patch(file,indexed[k])
                    sample.update(matches=[match(ref,test) for ref in references],
                                  **features(file,indexed[k]))
                stats['samples'][key]=sample
            out[folder+'_'+ext]=stats
    return out


def compare(root):
    cpu=root/'linux/reunion'
    r=m.manifest(root/'reunion/result.json')
    c=m.manifest(cpu/'cpu.json')
    assert len(r['frames'])==len(c['frames'])==280
    assert c['input']==m.digest(root/'states/index.json')
    assert r['identity']==m.manifest(root/'states/index.json')['origin']
    for name,v in c['audio']['stems'].items():
        assert v==r['audio']['stems'][name]==m.digest(cpu/f'{name}.wav')==m.digest(root/f'reunion/{name}.wav')
    delta=[]
    for i,(a,b) in enumerate(zip(r['frames'],c['frames'])):
        assert a['tick']==b['tick']==i and a['role']==b['role']
        images=[]
        for path,record in ((root/'reunion',a),(cpu,b)):
            file=path/f'frame_{i:03d}.png'
            assert m.digest(file)==record['sha256']
            with Image.open(file) as im:
                assert im.size==(704,396) and im.mode=='RGB'
                images.append(np.asarray(im,dtype='i2'))
        dif=np.abs(images[0]-images[1])
        delta.append([i,int(np.count_nonzero(dif)),int(dif.sum()),int(dif.max())])
    return dict(results=delta,channels=280*704*396*3,different=sum(x[1] for x in delta),
                absolute=sum(x[2] for x in delta),maximum=max(x[3] for x in delta),stems=c['audio']['stems'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--compare',action='store_true')
    p.add_argument('--pier',action='store_true')
    args=p.parse_args()
    if not __debug__:
        raise SystemExit('enable assertions')
    result=compare(args.root) if args.compare else measure(args.root,args.pier)
    print(json.dumps(result,indent=2,allow_nan=False))
