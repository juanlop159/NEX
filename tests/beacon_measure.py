"""Score all frames in the third shot against the same references on both sides of each comparison."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from creator_rgb import decode

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/beacon'))
from engine import digest,m,require
from orbit_measure import patch,reference,obs,picture,face_data,match

TURNS=(61,132,158,217)
SHOT=list(range(146,211))


def read_targets(root):
    source=root/'reference'
    face=json.loads((source/'ines.jsonl').read_text())['faces']
    require(len(face)==1,'frontal observation')
    return {**{key:reference(key) for key in ('nai','eli','luz')},
            'ines':patch(source/'subject.png',face[0])}


def summary(poses,ticks):
    keys=[str(t) for t in ticks]
    return dict(hits=sum(poses[k]['chosen']==poses[k]['target'] for k in keys),
                missing=[int(k) for k in keys if poses[k]['chosen'] is None])


def evaluate(path,refs,actors,decoded=False):
    data=m.manifest(path/'result.json')
    frames={v['tick']:v for v in data['frames']}
    faces=obs(path/('decoded.jsonl' if decoded else 'obs.jsonl'))
    ticks=sorted(set(SHOT+list(TURNS)))
    with tempfile.TemporaryDirectory() as folder:
        if decoded:
            require(digest(path/'film.mp4')==data['exports']['film.mp4'],'changed MP4')
            decode(path/'film.mp4',folder)
            require(len(list(Path(folder).glob('frame*png')))==280,'decoded length')
        poses={}
        for k in ticks:
            face=faces[k]
            pic=picture(Path(folder) if decoded else path,k)
            f=frames[k]
            require(decoded or digest(pic)==f['sha256'],'frame receipt')
            record=dict(target=actors[f['role']],chosen=None)
            if face:
                raw=patch(pic,face)
                scores={who:float(match(ref,raw)) for who,ref in refs.items()}
                record.update(chosen=max(scores,key=scores.get),scores=scores,pose=face_data(face).tolist())
            poses[str(k)]=record
    jumps={}
    for landmark in ('leftEye','rightEye','nose','outerLips'):
        pts={k:np.mean(faces[k][landmark],axis=0)*[704,396] for k in SHOT if faces[k]}
        d={k:float(np.linalg.norm(pts[k]-pts[k-1])) for k in pts if k-1 in pts}
        if d:
            k=max(d,key=d.get)
            jumps[landmark]=[k,d[k]]
    return dict(turns=summary(poses,TURNS),shot=summary(poses,SHOT),jumps=jumps,frames=poses)


def study(root,axis):
    refs=read_targets(root)
    old={k:v for k,v in refs.items() if k!='ines'}
    scores={}
    for label,source,actors,bank in [('station',axis/'station',['nai','eli'],old),
                                     ('quay',root/'original-ines',['ines','nai'],refs)]:
        for key,path in [('control',source),('beacon',root/label)]:
            values=scores[label+'_'+key]=dict(png=evaluate(path,bank,actors))
            if (path/'decoded.jsonl').exists():
                values['mp4']=evaluate(path,bank,actors,True)
        a=m.manifest(source/'result.json')['identity']
        b=m.manifest(root/label/'result.json')['identity']
        require(a['job']==b['take']['job'] and a['performance']==b['take']['actor'] and
                all(a[k]==b[k] for k in ('nex','backend','inputs')),'changed actor, job or backend')
    return scores


def cpu_study(root,folder):
    from PIL import Image
    scores=evaluate(folder,{k:reference(k) for k in ('nai','eli','luz')},['nai','eli'])
    values=[]
    for k in range(280):
        samples=[]
        for path in (root/'station',folder):
            with Image.open(picture(path,k)) as frame:
                samples.append(np.float32(frame))
        values.append(float(np.abs(samples[0]-samples[1]).mean()))
    scores.update(mae_vs_metal=values,missing=[k for k,v in obs(folder/'obs.jsonl').items() if not v])
    return scores


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('axis',type=Path,help='Axis controls or Linux movie directory with --cpu')
    p.add_argument('--cpu',action='store_true')
    args=p.parse_args()
    print(json.dumps((cpu_study if args.cpu else study)(args.root,args.axis),indent=2,allow_nan=False))
