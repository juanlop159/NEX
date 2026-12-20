"""Measure view-matched landmark drift on a return cut, using the first shot as a fixed reference."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from lumen_eyes import HERE,clock,control,digest
from lumen_rgb import receipt
from lumen_shape import measure


def landmarks(path):
    items=[json.loads(row) for row in path.read_text().splitlines()]
    assert len(items)==280
    data=[]
    for k,item in enumerate(items):
        assert item['file']==f'frame_{k:03d}.png' and len(item['faces'])==1,(path,k)
        face=item['faces'][0]
        row=[]
        for part,n in [('leftEye',6),('rightEye',6),('nose',8),('outerLips',14),
                       ('leftPupil',1),('rightPupil',1)]:
            xy=np.asarray(face[part],float)
            assert xy.shape==(n,2) and np.all((xy>=0)&(xy<=1))
            row.extend((xy*[704,396]).ravel())
        data.append(row)
    return np.array(data)


def metrics(exe,rows,a,b,pair=('iria','eli')):
    report={}
    for person,role,cut in [(pair[0],0,146),(pair[1],1,211)]:
        include=(rows[:,0]==role)&(rows[:,11]<=.04)
        first=np.flatnonzero(include&(np.arange(len(rows))<cut))
        back=np.flatnonzero(include&(np.arange(len(rows))>=cut))
        def pack(data,t):
            return np.column_stack((rows[t,1],data[t,:68]))
        targets=np.vstack([pack(x,back) for x in [a,b]])
        gallery=pack(a,first)[None]
        scores=measure(exe,gallery,targets)
        assert np.array_equal(scores,measure(exe,gallery,targets,'interpret'))
        score=scores.reshape(2,len(back),5)
        assert np.array_equal(score[0,:,0],score[1,:,0])
        side=np.abs(rows[back,1])>=15
        assert side.any()
        # Movement of the detected marker between renders of the same pose.
        moved=np.linalg.norm((b[back,68:]-a[back,68:]).reshape(-1,2,2),axis=-1)
        summary={}
        for name,mask in [('all',np.ones(len(back),bool)),('turn',side)]:
            s=score[:,mask,1:].astype(float)
            summary[name]=dict(n=int(mask.sum()),before=s[0].mean(0).tolist(),
                 after=s[1].mean(0).tolist(),pupil_shift_px=round(float(moved[mask].mean()),4),
                 worst_pupil_shift_px=round(float(moved[mask].max()),4),
                 worst=int(back[mask][np.argmax(s[1,:,-1]-s[0,:,-1])]),
                 worse=back[mask][s[1,:,-1]>s[0,:,-1]].tolist(),
                 better=back[mask][s[1,:,-1]<s[0,:,-1]].tolist())
        report[person]=summary
    return report


def audit(exe,rows,original,after,pair):
    a,b=map(landmarks,[original,after])
    return dict(observed=[digest(f) for f in (original,after)],people=metrics(exe,rows,a,b,pair))


def capture(root,takes):
    root.mkdir()
    source=HERE.parent/'orbit/observe.swift'
    observer=root/'observe'
    subprocess.run(['swiftc','-module-cache-path',root/'modules',source,'-o',observer],
                   check=True,timeout=180)
    proof={'observer':digest(source),'binary':digest(observer),'records':{}}
    for folder,tag in zip(takes,('duo','perfil')):
        movie=folder/'kit/film.mp4'
        rgb=root/('decoded-'+tag)
        rgb.mkdir()
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-c:v','h264',
                        *clock(movie,True),'-fps_mode','passthrough','-start_number','0',
                        '-threads','2',rgb/'frame_%03d.png'],check=True,timeout=90)
        for medium,path in [('png',folder/'turn'),('mp4',rgb)]:
            name=f'{medium}-{tag}.jsonl'
            images=[path/f'frame_{k:03d}.png' for k in range(280)]
            hashes=[digest(p) for p in images]
            with (root/name).open('xb') as dest:
                subprocess.run([observer,*images],stdout=dest,check=True,timeout=180)
            assert hashes==[digest(p) for p in images]
            proof['records'][name]=dict(movie=digest(movie),manifest=digest(folder/'turn/result.json'),
                                         inputs=hashes,output=digest(root/name))
    (root/'observation.json').write_text(json.dumps(proof,separators=(',',':')))


def verify(root,takes):
    proof=json.loads((root/'observation.json').read_bytes())
    assert proof['observer']==digest(HERE.parent/'orbit/observe.swift')
    assert proof['binary']==digest(root/'observe')
    for folder,tag in zip(takes,('duo','perfil')):
        for medium,path in [('png',folder/'turn'),('mp4',root/('decoded-'+tag))]:
            name=f'{medium}-{tag}.jsonl'
            entry=proof['records'][name]
            assert entry['output']==digest(root/name)
            assert entry['movie']==digest(folder/'kit/film.mp4')
            assert entry['manifest']==digest(folder/'turn/result.json')
            assert entry['inputs']==[digest(path/f'frame_{k:03d}.png') for k in range(280)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('observations',type=Path)
    p.add_argument('--capture',action='store_true',help='macOS only, use a new observations folder')
    p.add_argument('--muelle',action='store_true')
    a=p.parse_args()
    pair=['vera' if a.muelle else 'iria','eli']
    exe=a.nex.resolve()
    _,_,rows,_=control(exe,HERE/pair[0]/'set/scene/control')
    takes=[a.before,a.after]
    docs=[receipt(d/'turn') for d in takes]
    assert docs[0]['identity']['take']['job']['pair']==pair and docs[1]['identity']['take']['job']['pair']==pair
    assert docs[0]['lens']==docs[1]['lens'] and docs[0]['response_lens']==docs[1]['response_lens']
    base,active=[d['identity']['continuity'] for d in docs]
    if a.muelle:
        assert not {'lateral','profile'}.intersection(base) and active['lateral']['level']==100
        extra={name:digest(HERE/name) for name in ('flank.py','regrain.nex','surface_detail.py')}
        assert active==dict(base,lateral=active['lateral'],programs={**base['programs'],**extra})
    else:
        assert 'lateral' not in base and 'lateral' not in active
        assert 'profile' not in base and active['profile']==100
    for name in ('parent','control','input','frames','performer','response','nex','fixation'):
        assert base[name]==active[name]
    for folder,doc in zip(takes,docs):
        assert digest(folder/'kit/film.mp4')==doc['exports']['film.mp4']
        for k,row in enumerate(doc['frames']):
            assert row['role']==rows[k,0] and row['yaw']==rows[k,1]
            assert digest(folder/'turn'/f'frame_{k:03d}.png')==row['sha256']
    if a.capture:
        capture(a.observations,takes)
    verify(a.observations,takes)
    result=dict(movies=[digest(d/'kit/film.mp4') for d in takes])
    for mode in ('png','mp4'):
        files=[a.observations/f'{mode}-{tag}.jsonl' for tag in ('duo','perfil')]
        result[mode]=audit(exe,rows,*files,pair)
    print(json.dumps(result,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
