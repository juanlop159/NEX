"""Check a two-pass premiere using the unmodified performance as the edit reference."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from lumen_estreno import read,rgb,movie,sha,STEMS
from lumen_eyes import control
from join import choose
from master import verify


def routing(exe):
    data=[[k,.2 if k%3 else 0,int(k%3==0),int(k%3==1)] for k in range(280)]
    data[0][1]=.04
    data[1][1]=.04001
    invalid=[data[:-1],data+[data[0]]]
    for k,col,value in [(1,0,2),(1,1,-.1),(1,1,1.001),(1,2,1),(0,3,1),(0,2,.5),
                        (1,3,-1),(1,1,.04),(0,1,.04001)]:
        case=deepcopy(data)
        case[k][col]=value
        invalid.append(case)
    for j in (2,3):
        case=deepcopy(data)
        for row in case:
            row[j]=0
        invalid.append(case)
    with tempfile.TemporaryDirectory() as t:
        for engine in ('run','interpret'):
            assert choose(exe,Path(t),data,engine)==[float(k%3!=0) for k in range(280)]
            for case in invalid:
                try:
                    choose(exe,Path(t),case,engine)
                except subprocess.CalledProcessError as error:
                    assert error.returncode>0 and not error.output
                else:
                    raise AssertionError('invalid join accepted')
    return dict(engines=2,rejected_per_engine=len(invalid))


def decoded_evidence(movie_path,sources,original,edits):
    # A full-frame error can miss all six eyelid edits. Compare only
    # high-contrast samples to the two candidate pictures on each tick.
    args=['ffmpeg','-v','error','-nostdin','-xerror','-threads','2','-i',movie_path,
          '-map','0:v:0','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    errors=[]
    local={key:dict(pixels=0,edited=0,original=0) for key in ['iris','reopen']}
    labels={k:key for key,ticks in zip(local,edits,strict=True) for k in ticks}
    with subprocess.Popen(args,stdout=subprocess.PIPE) as proc:
        for k,(name,path) in enumerate(sources.items()):
            photo=np.frombuffer(rgb(path),np.uint8).reshape(-1,3).astype(np.int16)
            pixels=np.frombuffer(proc.stdout.read(photo.size),np.uint8).reshape(-1,3)
            assert pixels.shape==photo.shape
            errors.append(float(np.abs(pixels-photo).mean()))
            if k in labels:
                before=np.frombuffer(rgb(original/name),np.uint8).reshape(-1,3)
                ids=np.flatnonzero(np.abs(photo-before).max(axis=1)>=8)
                crop=pixels[ids].astype(np.int16)
                score=local[labels[k]]
                score['pixels']+=len(ids)
                score['edited']+=int(np.abs(crop-photo[ids]).sum())
                score['original']+=int(np.abs(crop-before[ids]).sum())
        assert not proc.stdout.read(1) and proc.wait()==0
    return errors,local


def visible(score):
    return score['pixels']>0 and score['edited']<score['original']


def audit(exe,scene,acting,opening,study,kit,controls=False):
    original=scene/'scene/control'
    _,_,rows,cue=control(exe,original)
    folders=[original,scene/'turn',acting/'final',opening,study]
    docs=[read(p/'result.json') for p in folders]
    base,night,show,reopen,eyes=docs
    info=read(kit/'manifest.json')
    assert info['version']=='nex-premiere/2' and info['unet']==0
    assert info['nex']==eyes['nex']==sha(exe)==reopen['identity']['compiler']
    for i,name in enumerate(['control','night','performance','receipt','iris']):
        assert info[name]==sha(folders[i]/'result.json')
        if i<3:
            assert info[name]==eyes[name]==reopen['identity'][name]
    assert info['accent_sample']==base['audio']['accent_sample']==cue['accent']*2400
    assert [info[k] for k in ('frames','fps','sample_rate')]==[280,20,48000]
    assert all(len(d['frames'])==280 for d in docs)
    sources={}
    edits=[[],[]]
    frames=[]
    for k in range(280):
        name=f'frame_{k:03}.png'
        original_hash=sha(folders[2]/name)
        assert original_hash==show['frames'][k]['sha256']
        changed=[]
        for j,p in enumerate([study,opening]):
            item=[eyes,reopen][j]['frames'][k]
            assert item['tick']==k and item['yaw']==rows[k,1] and item['role']==rows[k,0]
            assert item['sha256']==sha(p/name)
            if item['sha256']!=original_hash:
                changed.append(j)
                edits[j].append(k)
        assert len(changed)<=1
        if changed:
            assert (rows[k,11]>.04)==bool(changed[0])
        # Derive the expected file from the actual set of differences,
        # independently of the router's choice for an unedited pose.
        sources[name]=([study,opening][changed[0]] if changed else folders[2])/name
        frames.append(dict(sha256=sha(sources[name])))
    assert all(edits) and edits[1]==[c['tick'] for c in reopen['changes']]
    assert info['lid_frames']==np.flatnonzero(rows[:,11]>.04).tolist()
    assert set(info['sha256'])=={p.name for p in kit.iterdir()}-{'manifest.json'}
    for name,h in info['sha256'].items():
        assert sha(kit/name)==h
    assert info['photos']
    for p in info['photos']:
        k=p['tick']
        name=f'frame_{k:03}.png'
        assert p==dict(tick=k,file=name,ms=k*50,sample=k*2400)
        assert sha(kit/name)==sha(sources[name])
    for s in STEMS:
        name=s+'.wav'
        assert sha(kit/name)==sha(original/name)==base['audio']['stems'][s]
        with wave.open(str(kit/name),'rb') as wav:
            assert wav.getparams()[:4]==(2,2,48000,672000)
    movie(kit/'film.mp4')

    class Expected:
        def __truediv__(self,name):
            return sources[name]

    proof=verify(kit/'master.mkv',Expected(),frames,kit/'resonance.wav')
    assert proof==info['master']
    errors,local=decoded_evidence(kit/'film.mp4',sources,folders[2],edits)
    assert max(errors)<5
    assert all(map(visible,local.values())),local
    negative={}
    if controls:
        for path,missing in [(opening,'iris'),(study,'reopen')]:
            _,test=decoded_evidence(path/'film.mp4',sources,folders[2],edits)
            assert not visible(test[missing]),test
            negative[missing]=test[missing]
    # Same AAC payload and decoded audio as the unedited performance.
    def sound(file,codec):
        data=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-i',file,
              '-map','0:a:0',*codec,'pipe:1'],timeout=40)
        assert data
        return hashlib.sha256(data).hexdigest()
    audio={}
    for label,codec in [('aac',['-c:a','copy','-f','adts']),('pcm',['-f','s16le'])]:
        h=sound(kit/'film.mp4',codec)
        assert h==sound(folders[2]/'film.mp4',codec)
        audio[label]=h
    return dict(local=local,missing_edits=negative,iris=len(edits[0]),reopened=edits[1],unchanged=280-sum(map(len,edits)),audio=audio,
                mean_error=float(np.mean(errors)),max_error=max(errors),**proof)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--film',type=Path,nargs=5,metavar=('SET','ACTUAR','PARPADEO','IRIS','KIT'))
    p.add_argument('--controls',action='store_true',help='also measure both incomplete movies')
    a=p.parse_args()
    print(json.dumps(routing(a.nex.resolve())))
    if a.film:
        print(json.dumps(audit(a.nex.resolve(),*a.film,controls=a.controls)))
