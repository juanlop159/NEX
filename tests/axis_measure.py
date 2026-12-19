"""Measure matching texture in the saved PNGs, both eyes and CPU parity before compression."""
import argparse
import json
from pathlib import Path
import wave

import numpy as np
from PIL import Image

from axis_check import timeline,verify_rays,m,require,digest
from orbit_measure import reference,patch,match,obs,face_data,picture,PEAKS,SAMPLES,decode


def poses(folder,rows,job,refs):
    faces=obs(folder/'obs.jsonl')
    results={}
    for k in SAMPLES:
        actor=job['pair'][int(rows[k,0])]
        f=faces[k]
        if f is None:
            results[str(k)]=dict(actor=actor,best=None)
            continue
        raw=patch(picture(folder,k),f)
        scores={key:float(match(ref,raw)) for key,ref in refs.items()}
        results[str(k)]=dict(actor=actor,best=max(scores,key=scores.get),scores=scores,
                             measurements=face_data(f).tolist())
    return results


def measure(nex,root):
    refs={key:reference(key) for key in ('nai','eli','luz')}
    metrics={}
    for name in ('station','station-2','pier'):
        path=root/name
        doc=m.manifest(path/'result.json')
        ident=doc['identity']
        job=ident['job']
        _,rows,_=timeline(nex,job,ident['performance'])
        row=metrics[name]=dict(max_miss=verify_rays(rows))
        for ext in ('obs','decoded'):
            # Same landmark analysis on uncompressed and decoded frames.
            faces=obs(path/(ext+'.jsonl'))
            require(sorted(faces)==list(range(280)),'observation count')
            row[ext]=dict(missing=[k for k,f in faces.items() if not f],blinks={})
            for k in np.flatnonzero(rows[:,11]==1):
                near=[face_data(faces[t])[2:] for t in (k-4,k-3,k+4,k+5)
                      if faces[t] and rows[t,26]==rows[k,26]]
                ratio=face_data(faces[k])[2:]/np.median(near,axis=0) if faces[k] and len(near)>=3 else None
                row[ext]['blinks'][str(k)]=None if ratio is None else ratio.tolist()
        if name=='station-2':
            continue
        seek=root/('seek-'+name)
        seek=m.manifest(seek/'result.json' if seek.exists() else seek.with_suffix('.json'))
        require(len(seek['frames'])==25 and all(doc['frames'][f['tick']]==f
                for f in seek['frames']),'seek mismatch')
        row['seek']=[f['tick'] for f in seek['frames']]
        for kind in ('control-','static-',''):
            target=root/(kind+name)
            other=m.manifest(target/'result.json')['identity']
            require(all(other[k]==ident[k] for k in ('job','nex','inputs','backend')),'control mismatch')
            row[kind.strip('-') or 'live']=poses(target,rows,job,refs)
    metrics['turns']={k:sum(metrics[t][k][str(i)]['actor']==metrics[t][k][str(i)]['best']
                     for t in ('station','pier') for i in PEAKS) for k in ('control','static','live')}
    for name in ('crossing','reply'):
        folder=root/name
        if not folder.exists():
            continue
        ident=m.manifest(folder/'result.json')['identity']
        job=ident['job']
        _,rows,_=timeline(nex,job,ident['performance'])
        metrics[name]=poses(folder,rows,job,refs)
    return metrics


def media(root):
    report={}
    for suffix in ('','-2','-3'):
        folder=root/('station'+suffix)
        doc=m.manifest(folder/'result.json')
        stems=doc['audio']['stems']
        standalone=root/('music'+suffix)
        record=standalone/'audio.json' if standalone.exists() else standalone.with_suffix('.json')
        require(stems==m.manifest(record)['stems'],'standalone audio')
        if not (folder/'resonance.wav').exists() and (root/'SHA256SUMS').exists():
            stems={}  # the public study only carries the receipts, PNG samples and MP4
        for key,h in stems.items():
            path=folder/(key+'.wav')
            require(h==digest(path),'changed WAV')
            with wave.open(str(path),'rb') as wav:
                require((wav.getnframes(),wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==
                        (672000,48000,2,2),'PCM format')
        video,pcm=decode(folder)
        require(len(video)==280 and len(pcm)>=672000,'incomplete exports')
        if suffix:
            report[suffix]=dict(decoded_frames_changed=sum(x!=y for x,y in zip(before,video)),
                                decoded_samples_changed=int(np.count_nonzero((sound!=pcm).any(axis=1))))
        before,sound=video,pcm
    return report


def cpu(root,folder):
    a=m.manifest(root/'station/result.json')
    b=m.manifest(folder/'cpu.json')
    require(len(a['frames'])==len(b['frames'])==280,'frame count')
    sums=[]
    for i,(src,dst) in enumerate(zip(a['frames'],b['frames'])):
        values=[]
        for doc,path in ((src,root/'station'),(dst,folder)):
            frame=picture(path,i)
            require(doc['tick']==i and digest(frame)==doc['sha256'],'frame mismatch')
            with Image.open(frame) as im:
                values.append(np.array(im,dtype='i2'))
        diff=abs(values[1]-values[0])
        sums.append([int(diff.max()),int(diff.sum()),int(np.count_nonzero(diff))])
    return dict(max=max(t[0] for t in sums),mae=sum(t[1] for t in sums)/(280*704*396*3),
                stems_identical=a['audio']['stems']==b['audio']['stems'],ticks=sums)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--cpu',type=Path)
    a=p.parse_args()
    result=measure(a.nex.resolve(),a.root)
    result['audio']=media(a.root)
    if a.cpu:
        result['cpu']=cpu(a.root,a.cpu)
    print(json.dumps(result,indent=2,allow_nan=False))
