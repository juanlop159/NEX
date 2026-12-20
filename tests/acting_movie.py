"""Audit delivered frames, timings, PCM, edits and actual cache reuse on a directed night."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
from performance import compile_take,fingerprint

STEMS=('air','music','accent','resonance')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stream(file,track,fmt):
    return subprocess.check_output(['ffmpeg','-nostdin','-xerror','-v','error','-i',file,
                                    '-map',track,'-c','copy','-f',fmt,'-'],timeout=60)


def picture(folder,k):
    return folder/f'frame_{k:03d}.png'


def wav(folder,info,n,hit):
    audio=info['audio']
    assert audio['accent_sample']==hit*2400 and set(audio['stems'])==set(STEMS)
    assert abs(audio['lufs']+17.5)<.01
    for name in STEMS:
        path=folder/(name+'.wav')
        assert sha(path)==audio['stems'][name]
        with wave.open(str(path)) as sound:
            assert sound.getparams()[:4]==(2,2,48000,n*2400)
            samples=np.frombuffer(sound.readframes(n*2400),'<i2').reshape(-1,2)
        assert len(samples)==n*2400 and samples.any()
        if name=='accent':
            assert not samples[:hit*2400].any() and samples[hit*2400:(hit+1)*2400].any()
            first=int(np.flatnonzero(np.any(samples,axis=1))[0])
    return first


def frames(folder,doc,n):
    for k,f in enumerate(doc['frames']):
        assert f['tick']==k and f['step']>.12 and f['sha256']==sha(picture(folder,k))
    assert len(doc['frames'])==n and doc['minimum_step']==min(x['step'] for x in doc['frames'])
    assert len(set(doc['reused']))==len(doc['reused']) and set(doc['reused'])<=set(range(n))
    assert set(doc['exports'])=={'film.mp4','film.avi'}
    for name,digest in doc['exports'].items():
        assert sha(folder/name)==digest


def decode(folder,n):
    movie=folder/'film.mp4'
    v,a=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',movie],
                                           timeout=60))['streams']
    assert [v[k] for k in ('codec_name','width','height','avg_frame_rate','nb_frames')]==[
        'h264',512,512,'20/1',str(n)]
    assert (a['codec_name'],a['sample_rate'],a['channels'])==('aac','48000',2)
    assert all(float(row['duration'])==n/20 and float(row['start_time'])==0 for row in (v,a))
    args=['ffmpeg','-xerror','-v','error','-nostdin','-threads','2','-i',movie]
    pcm=subprocess.check_output(args+['-map','0:a','-f','s16le','-'],timeout=60)
    assert n*2400*4<=len(pcm)<(n*2400+1024)*4
    digest=hashlib.sha256()
    peak=0.
    with subprocess.Popen(args+['-map','0:v','-fps_mode','passthrough','-pix_fmt','rgb24',
                                '-f','rawvideo','-'],stdout=subprocess.PIPE) as pipe:
        for k in range(n):
            raw=pipe.stdout.read(512*512*3)
            decoded=np.frombuffer(raw,np.uint8).reshape(512,512,3)
            with Image.open(picture(folder,k),formats=['PNG']) as f:
                assert f.mode=='RGB' and f.size==(512,512)
                rgb=np.asarray(f,np.int16)
                digest.update(f.tobytes())
            peak=max(peak,float(np.mean(np.abs(decoded-rgb))))
        assert not pipe.stdout.read(1) and pipe.wait(timeout=30)==0
    assert peak<5,peak
    return dict(max_frame_mae=peak,rgb=digest.hexdigest(),aac_bytes=len(pcm))


def compare_light(folder,base,doc,n):
    other=read(base/'result.json')
    assert doc['reflections'] and not other['reflections']
    assert all(doc[k]==other[k] for k in ('programs','source','plan','timing','cue','parent','alignment','eyelid','iris'))
    assert doc['audio']['stems']==other['audio']['stems']
    assert stream(folder/'film.mp4','0:a','adts')==stream(base/'film.mp4','0:a','adts')
    frames(base,other,n)
    count=closed=bright=0
    residual=[]
    prior=None
    max_width=0
    for k,(x,y) in enumerate(zip(doc['frames'],other['frames'],strict=True)):
        assert x['signal']==y['signal'] and x['controls']==y['controls']
        first,second=[np.asarray(Image.open(picture(path,k)),np.int16) for path in (folder,base)]
        delta=first-second
        mask=(delta!=0).any(-1)
        if x['controls'][8]>=.86:
            closed+=1
            assert not mask.any()
        if x['signal'][2]>=.82:
            bright+=1
            assert not mask.any()
        if mask.any():
            assert np.count_nonzero(mask)<5000
            rows,cols=np.nonzero(mask)
            max_width=max(max_width,int(cols.max()-cols.min()+1))
            assert rows.max()-rows.min()<70 and max_width<300
            count+=1
        if prior is not None:
            residual.append((float(np.abs(delta-prior).mean()),k))
        prior=delta
    assert 0<count<n and closed>0 and bright>0
    return dict(changed=count,closed=closed,bright=bright,width=max_width,
                worst_transition=max(residual))


def compare_eyelid(folder,variant,doc,n):
    alt=read(variant/'result.json')
    assert not doc['eyelid'] and alt['eyelid']
    assert all(doc[key]==alt[key] for key in (
        'version','source','programs','parent','stages','plan','timing','cue',
        'alignment','iris','reflections','minimum_step','side','rain','backend','preview'))
    assert sha(variant/'cue.json')==doc['cue']
    assert doc['audio']['stems']==alt['audio']['stems']
    wav(variant,alt,n,doc['plan']['accent'])
    assert stream(folder/'film.mp4','0:a','adts')==stream(variant/'film.mp4','0:a','adts')
    frames(variant,alt,n)
    fixed,changed=[],[]
    max_area=0
    for k,(a,b) in enumerate(zip(doc['frames'],alt['frames'],strict=True)):
        assert all(a[t]==b[t] for t in ('tick','step','signal','controls'))
        if not .10<a['controls'][8]<.86:
            assert a['sha256']==b['sha256']
            fixed.append(k)
            continue
        changed.append(k)
        pair=[]
        for path in (folder,variant):
            with Image.open(picture(path,k)) as f:
                pair.append(np.asarray(f.convert('RGB')))
        y,x=np.nonzero((pair[0]!=pair[1]).any(axis=-1))
        assert 0<len(y)<5000 and np.ptp(y)<70 and np.ptp(x)<300
        max_area=max(max_area,len(y))
    assert len(changed)==2*len(doc['timing']['blinks']) and changed
    assert alt['reused']==fixed
    return dict(partial=changed,unchanged=len(fixed),max_area=max_area,
                mp4=sha(variant/'film.mp4'),decode=decode(variant,n))


def audit(a):
    folder=a.film
    doc=read(folder/'result.json')
    parent=read(a.source/'result.json')
    assert doc['version']=='nex-directed/1' and not doc['preview']
    assert doc['programs']==fingerprint(a.nex) and doc['source']==sha(a.source/'result.json')
    assert doc['parent']==parent['parent']==sha(a.source/'assets/actor/actor.json')
    if doc['iris'] is not None:
        from types import SimpleNamespace
        from performance import identity
        from registration import register
        _,_,face,alignment,_,target=identity(SimpleNamespace(nex=a.nex,source=a.source))
        assert doc['alignment']==alignment
        _,_,fit=register(a.nex,a.source/'assets/actor/subject.png',target[2],face['style'],alignment)
        assert fit==doc['iris']
    for i,name in enumerate(('actor','pose','scene')):
        where=a.source/'assets'/name
        record=where/(name+'.json')
        assert doc['stages'][i]['cached'] and sha(record)==parent['stages'][i]['receipt']==doc['stages'][i]['receipt']
        assert sha(where/(['subject','closed','scene'][i]+'.f32'))==read(record)['sha256']
    plan,spec,controls,signals,cue=compile_take(a.nex,a.line,parent['side'],parent['seed'],parent['rain'])
    n=plan['frames']
    assert doc['plan']==plan and plan['unet']==0 and doc['timing']==spec
    assert doc['cue']==sha(folder/'cue.json') and cue==read(folder/'cue.json')
    assert all(r['signal']==s.tolist() and r['controls']==c.tolist() for r,s,c in
               zip(doc['frames'],signals[:-1],controls[:-1],strict=True))
    assert all(controls[k,8]==1 for k in spec['blinks'])
    assert [round(signals[k,4],6) for k in plan['beats']]==plan['turns'][:len(plan['beats'])]
    assert len(cue['power'])==n and cue['power'].index(max(cue['power']))==plan['accent']
    first=wav(folder,doc,n,plan['accent'])
    frames(folder,doc,n)
    report=dict(plan=plan,mp4=sha(folder/'film.mp4'),parent=doc['parent'],steps=doc['minimum_step'],
                first_nonzero=first,samples=n*2400,reused=len(doc['reused']),decode=decode(folder,n))
    if a.preview:
        stills=read(a.preview/'result.json')
        assert stills['preview'] and stills['audio'] is None and stills['exports'] is None
        assert all(stills[k]==doc[k] for k in ('programs','source','plan','cue','reflections','eyelid','iris'))
        for f in stills['frames']:
            assert sha(picture(a.preview,f['tick']))==f['sha256'] and f==doc['frames'][f['tick']]
        report['photos']=len(stills['frames'])
    if a.audio:
        audio=read(a.audio/'result.json')
        assert audio['version']=='nex-directed-sound/1' and audio['programs']==doc['programs']
        assert audio['source']==doc['source'] and doc['cue']==audio['cue']==sha(a.audio/'cue.json')
        assert wav(a.audio,audio,n,plan['accent'])==first and audio['audio']['stems']==doc['audio']['stems']
        assert not list(a.audio.glob('frame*'))
        report['audio_only']=True
    if a.eyelid:
        report['eyelid']=compare_eyelid(folder,a.eyelid,doc,n)
    if a.control:
        report['lighting']=compare_light(folder,a.control,doc,n)
    if a.resume:
        repeat=read(a.resume/'result.json')
        frames(a.resume,repeat,n)
        assert repeat['iris']==doc['iris']
        assert repeat['programs']==doc['programs'] and repeat['source']==doc['source']
        assert 0<len(repeat['reused'])<n and repeat['frames']==doc['frames']
        assert repeat['exports']==doc['exports'] and repeat['audio']['stems']==doc['audio']['stems']
        report['recovered']=repeat['reused']
    if a.remix:
        sound=read(a.remix/'result.json')
        frames(a.remix,sound,n)
        assert sound['iris']==doc['iris']
        assert sound['programs']==doc['programs'] and sound['source']==doc['source']
        assert sound['plan']['voice']!=plan['voice'] and sound['frames']==doc['frames']
        assert sound['reused']==list(range(n))
        assert stream(folder/'film.mp4','0:v','h264')==stream(a.remix/'film.mp4','0:v','h264')
        for stem in STEMS:
            same=sha(a.remix/(stem+'.wav'))==sha(folder/(stem+'.wav'))
            assert same==(stem in ('air','accent'))
        assert stream(folder/'film.mp4','0:a','adts')!=stream(a.remix/'film.mp4','0:a','adts')
        report['remix_reused']=n
    if a.edit:
        changed=read(a.edit/'result.json')
        frames(a.edit,changed,n)
        assert changed['iris']==doc['iris']
        assert changed['programs']==doc['programs'] and changed['source']==doc['source']
        assert changed['plan']['turns']!=plan['turns']
        assert bool(doc['volume'])==bool(changed['volume'])
        def same_history(k):
            a,b=doc['volume'],changed['volume']
            return not a or (a['maps'][str(k)]==b['maps'][str(k)] and
                             doc['frames'][k]['step']==changed['frames'][k]['step'])
        expected=[k for k,(u,v) in enumerate(zip(doc['frames'],changed['frames'],strict=True))
                  if u['signal']==v['signal'] and u['controls']==v['controls'] and same_history(k)]
        assert 0<len(expected)<n and expected==changed['reused']
        assert all(changed['frames'][k]==doc['frames'][k] for k in expected)
        assert any(r['sha256']!=s['sha256'] for r,s in zip(doc['frames'],changed['frames'],strict=True))
        report['edit_reused']=len(expected)
    return report


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('source',type=Path)
    p.add_argument('line')
    p.add_argument('film',type=Path)
    for option in ('control','preview','audio','resume','remix','edit','eyelid'):
        p.add_argument('--'+option,type=Path)
    a=p.parse_args()
    a.nex=a.nex.resolve()
    print(json.dumps(audit(a)))
