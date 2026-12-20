"""Return-cut landmark and consecutive pupil displacement diagnostics for local Iris studies."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from lumen_eyes import HERE,control,digest,clock
from lumen_flag_return import audit,landmarks
from lumen_rgb import receipt

SWIFT=HERE.parent/'orbit/observe.swift'


def files(doc,medium):
    if medium=='png':
        return [f['sha256'] for f in doc['frames']]
    return [doc['exports']['film.mp4']]


def capture(root,paths,docs):
    root.mkdir()
    with tempfile.TemporaryDirectory(dir=root) as folder:
        tmp=Path(folder)
        observer=tmp/'observe'
        subprocess.run(['swiftc','-module-cache-path',tmp/'modules',SWIFT,'-o',observer],check=True,timeout=180)
        proof=dict(source=digest(SWIFT),binary=digest(observer),files={})
        for src,doc,tag in zip(paths,docs,('before','after'),strict=True):
            movie=src/'film.mp4'
            decoded=tmp/tag
            decoded.mkdir()
            subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-c:v','h264',
                            *clock(movie,True),'-fps_mode','passthrough','-start_number','0',
                            '-threads','2',decoded/'frame_%03d.png'],check=True,timeout=90)
            for medium,loc in [('png',src),('mp4',decoded)]:
                out=f'{tag}-{medium}.jsonl'
                frames=[loc/f'frame_{k:03}.png' for k in range(280)]
                hashes=list(map(digest,frames))
                if medium=='png':
                    assert files(doc,'png')==hashes
                with (root/out).open('xb') as handle:
                    subprocess.run([observer,*frames],stdout=handle,check=True,timeout=240)
                assert list(map(digest,frames))==hashes
                proof['files'][out]=dict(receipt=digest(src/'result.json'),inputs=files(doc,medium),
                                        rgb=hashes,output=digest(root/out))
        (root/'proof.json').write_text(json.dumps(proof,separators=(',',':')))


def motion(rows,source,study,role):
    # Only consecutive open-eye pairs in the same shot. The residual is
    # relative to the unmodified gaze path, not a speed limit for acting.
    mask=(rows[:,0]==role)&(rows[:,11]<=.04)
    same=rows[1:,26]==rows[:-1,26]
    eligible=mask[1:] & mask[:-1] & same
    offset=(study[:,68:]-source[:,68:]).reshape(-1,2,2)
    distance=np.linalg.norm(offset[mask],axis=2)
    step=np.linalg.norm(np.diff(offset,axis=0)[eligible],axis=2)
    worst=np.flatnonzero(eligible)[np.argmax(step.max(1))]+1
    return dict(open=int(mask.sum()),pairs=int(eligible.sum()),mean=float(distance.mean()),
                max=float(distance.max()),velocity_error=float(step.mean()),
                p95_velocity_error=float(np.percentile(step,95)),worst_end_tick=int(worst))


def check(nex,scene,acting,study,root,record):
    ref,_,rows,_=control(nex,scene/'scene/control')
    names=ref['identity']['take']['job']['pair']
    assert ref['identity']['take']['job']['cuts']==[82,146,211]
    paths=(acting/'final',study)
    docs=tuple(map(receipt,paths))
    assert docs[1]['control']==digest(scene/'scene/control/result.json')==docs[0]['identity']['original']
    assert docs[1]['performance']==digest(paths[0]/'result.json')
    assert docs[1]['nex']==docs[0]['identity']['compiler']==digest(nex)
    for folder,doc in zip(paths,docs):
        assert len(doc['frames'])==280
        assert digest(folder/'film.mp4')==doc['exports']['film.mp4']
        for k,f in enumerate(doc['frames']):
            assert f['role']==rows[k,0] and f['yaw']==rows[k,1]
            assert digest(folder/f'frame_{k:03}.png')==f['sha256']
    if record:
        capture(root,paths,docs)
    proof=json.loads((root/'proof.json').read_bytes())
    assert proof['source']==digest(SWIFT)
    results={}
    for medium in ('png','mp4'):
        inputs=[]
        decoded=[]
        for src,doc,tag in zip(paths,docs,('before','after'),strict=True):
            path=root/f'{tag}-{medium}.jsonl'
            p=proof['files'][path.name]
            assert p['receipt']==digest(src/'result.json') and p['output']==digest(path)
            assert p['inputs']==files(doc,medium)
            assert len(p['rgb'])==280
            if medium=='png':
                assert p['rgb']==files(doc,'png')
            decoded.append(p['rgb'])
            inputs.append(path)
        a,b=map(landmarks,inputs)
        results[medium]=audit(nex,rows,*inputs,names)
        # Negative control. Identical source PNGs can still decode to
        # different pixels in two predictive video streams.
        unchanged=(np.equal(*[files(doc,'png') for doc in docs])) & (rows[:,11]<=.04)
        assert unchanged.any()
        moved=np.linalg.norm((a-b)[unchanged,68:].reshape(-1,2),axis=1)
        different=np.not_equal(*decoded) & unchanged
        if medium=='png':
            assert not different.any() and not moved.any()
        results[medium]['unchanged_open']=dict(frames=int(unchanged.sum()),
            changed_rgb=int(different.sum()),mean_px=float(moved.mean()),max_px=float(moved.max()))
        for role,name in enumerate(names):
            results[medium]['people'][name]['motion']=motion(rows,a,b,role)
    return results


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['nex','scene','performance','study','observations']:
        p.add_argument(n,type=Path)
    p.add_argument('--capture',action='store_true',help='capture with Vision on macOS in a new directory')
    a=p.parse_args()
    if a.capture and (sys.platform!='darwin' or a.observations.exists()):
        p.error('capture requires macOS and a new directory')
    result=check(a.nex.resolve(),a.scene,a.performance,a.study,a.observations,a.capture)
    print(json.dumps(result,separators=(',',':'),allow_nan=False))
