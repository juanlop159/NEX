"""Evaluate an exploratory relight on an entire shot, including blinks and the selection tick."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from axis_check import digest,m,HERE,require
from orbit_measure import reference,obs,picture,patch,match


def evaluate(root,decoded=False):
    src=root/'station'
    dst=root/'hold'
    record=m.manifest(dst/'lamp.json')
    doc=m.manifest(src/'result.json')
    require(record['parent']==digest(src/'result.json') and record['source']==digest(HERE/'lamp/hold.py')
            and record['audio']['stems']==doc['audio']['stems'] and record['unet']==0,'parent, source or score')
    require(len(record['frames'])==280 and record['changed']==list(range(146,211)),'shot')
    require(record['exports']['film.mp4']==digest(dst/'film.mp4'),'MP4')
    for k,(a,b) in enumerate(zip(doc['frames'],record['frames'])):
        require((a==b)==(k not in record['changed']),'out-of-shot change')
    refs={n:reference(n) for n in ('nai','eli','luz')}
    result={}
    for folder,receipt in [(src,doc),(dst,record)]:
        faces=obs(folder/('decoded.jsonl' if decoded else 'obs.jsonl'))
        if decoded:
            temp=tempfile.TemporaryDirectory()
            subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',folder/'film.mp4',
                            '-vf',r'select=between(n\,146\,210)','-fps_mode','passthrough',
                            '-threads','2','-start_number','146',temp.name+'/frame_%03d.png'],check=True)
        else:
            temp=None
        row={}
        for k in record['changed']:
            face=faces[k]
            path=picture(Path(temp.name) if decoded else folder,k)
            require(decoded or digest(path)==receipt['frames'][k]['sha256'],'frame mismatch')
            if not face:
                row[k]=dict(best=None)
                continue
            raw=patch(path,face)
            values={n:float(match(ref,raw)) for n,ref in refs.items()}
            row[k]=dict(best=max(values,key=values.get),scores=values)
        if temp:
            temp.cleanup()
        result[folder.name]=dict(all=sum(v['best']=='nai' for v in row.values()),
            other64=sum(v['best']=='nai' for i,v in row.items() if i!=158),frames={str(k):v for k,v in row.items()})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--decoded',action='store_true')
    a=p.parse_args()
    print(json.dumps(evaluate(a.root,a.decoded),allow_nan=False,indent=2))
