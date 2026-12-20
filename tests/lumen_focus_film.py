"""Decode a finished, focused night take against its independent source and eye edits."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from lumen_eyes import HERE,audio,control
from lumen_estreno import read,rgb,movie,sha,STEMS
from lumen_rgb import raw
from chart import WEIGHTS


@contextmanager
def video(file):
    cmd=['ffmpeg','-v','error','-xerror','-nostdin','-threads','2','-i',file,
         '-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        def frame():
            data=proc.stdout.read(704*396*3)
            return np.frombuffer(data,np.uint8).reshape(396,704,3)
        yield frame
        assert not proc.stdout.read(1) and proc.wait()==0


def audit(a):
    kit=a.kit
    master=kit/'master.mkv'
    stream=kit/'film.mp4'
    info=read(kit/'manifest.json')
    folders=[a.scene/'scene/control',a.scene/'turn',a.acting/'final',a.opening,a.iris]
    base,night,show,reopen,iris=[read(p/'result.json') for p in folders]
    _,_,rows,cue=control(a.nex,folders[0])
    assert info['version']=='nex-premiere/3' and info['unet']==0
    assert info['nex']==sha(a.nex)==iris['nex'] and info['rows']==base['identity']['rows']
    assert info['accent_sample']==cue['accent']*2400==base['audio']['accent_sample']
    assert [info[k] for k in ('frames','fps','sample_rate')]==[280,20,48000]
    for p,key in zip(folders,('control','night','performance','receipt','iris'),strict=True):
        assert info[key]==sha(p/'result.json')
    for file in ('focus_pass.py','focus_cap.nex','focus_layer.py','jaw.py'):
        assert info['programs'][file]==sha(HERE/file)
    assert info['programs']['estreno']==sha(HERE.parents[1]/'estreno')
    assert info['lid_frames']==np.flatnonzero(rows[:,11]>.04).tolist()
    proof=info['focus']
    assert proof['control']==info['control'] and proof['version']=='nex-focus/1' and proof['unet']==0
    assert proof['decoder']==WEIGHTS['taesd_decoder']
    samples=proof['frames']
    selected=np.flatnonzero((rows[:,0]==1)&(abs(rows[:,1])<20)).tolist()
    assert [item['tick'] for item in samples]==selected
    by_tick={item['tick']:item for item in samples}
    assert set(info['sha256'])=={p.name for p in kit.iterdir()}-{'manifest.json'}
    for name,digest in info['sha256'].items():
        assert sha(kit/name)==digest
    for stem in STEMS:
        name=stem+'.wav'
        assert sha(kit/name)==sha(folders[0]/name)==base['audio']['stems'][stem]
    assert audio(stream)==audio(folders[2]/'film.mp4')
    movie(stream)
    pcm=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',master,
                                 '-map','0:a:0','-f','s16le','pipe:1'],timeout=60)
    with wave.open(str(kit/'resonance.wav'),'rb') as w:
        assert w.getparams()[:4]==(2,2,48000,672000) and w.readframes(672000)==pcm
    photos={p['tick']:p for p in info['photos']}
    assert photos and len(photos)==len(info['photos'])
    reference={}
    if a.probe:
        pilot=read(a.probe/'probe.json')
        assert pilot['source']==info['control'] and pilot['unet']==0
        reference={f['tick']:f for f in pilot['frames']}
        assert reference and set(reference)<=set(range(280))
    changed=[]
    pixels=protected=overlap=0
    rollbacks=[]
    residual=[]
    worst=0.
    total=sha256()
    local=np.zeros(3,np.int64)
    with video(master) as take,video(stream) as h264:
        for k,row in enumerate(rows):
            name=f'frame_{k:03d}.png'
            # Choose by actual pixel edits independently of the NEX route.
            orig=raw(folders[0],base,k)
            acting=raw(folders[2],show,k)
            blinking=raw(folders[3],reopen,k)
            eyes=raw(folders[4],iris,k)
            eye=not np.array_equal(acting,eyes)
            blink=not np.array_equal(acting,blinking)
            assert not (eye and blink)
            assert not eye or row[11]<=.04
            assert not blink or row[11]>.04
            before=eyes if eye else blinking if blink else acting
            after=take()
            total.update(after.tobytes())
            if k in photos:
                assert photos[k]==dict(tick=k,file=name,ms=k*50,sample=k*2400)
                assert rgb(kit/name)==after.tobytes()
            delta=(before!=after).any(-1)
            if k not in by_tick:
                assert not delta.any(),k
            else:
                item=by_tick[k]
                assert int(delta.sum())==item['changed'],k
                marked=(orig!=before).any(-1)
                assert not (delta&marked).any(),k
                protected+=int(marked.sum())
                overlap+=item['overlap']
                pixels+=int(delta.sum())
                if delta.any():
                    changed.append(k)
                    assert item['alpha']>0
            # Compare any separately rendered pilot samples on the raw
            # unchanged surface. Keep differences visible in the report.
            if k in reference:
                item=reference[k]
                assert sha(folders[0]/name)==item['source'] and sha(a.probe/name)==item['trial']
                probe=np.frombuffer(rgb(a.probe/name),np.uint8).reshape(after.shape)
                free=(orig==before).all(-1)
                err=np.abs(after.astype(np.int16)-probe)[free]
                if k not in by_tick or by_tick[k]['overlap']==0:
                    assert not err.any(),(k,err.max())
                rollbacks.append(dict(tick=k,peak=int(err.max()),channels=int(np.count_nonzero(err))))
            mp4=h264().astype(np.int16)
            error=np.abs(mp4-after)
            worst=max(worst,float(error.mean()))
            high=np.abs(after.astype(np.int16)-before).max(-1)>=8
            if high.any():
                local+=[int(high.sum()),int(error[high].sum()),int(np.abs(mp4[high]-before[high]).sum())]
            correction=after.astype(np.int16)-before
            if k and rows[k-1,26]==row[26] and (k in by_tick or k-1 in by_tick):
                step=np.abs(correction-last)
                residual.append((k,float(step.mean()),int(step.max())))
            last=correction
    assert changed and protected and worst<5
    assert local[0]>0 and local[1]<local[2],local
    assert info['master']==dict(format='ffv1/bgr0+pcm_s16le',rgb24_sha256=total.hexdigest(),
        pcm_sha256=sha256(pcm).hexdigest(),verified_frames=280,verified_samples=672000)
    assert set(photos)<=set(range(280))
    return dict(verified_frames=280,verified_samples=672000,changed=changed,pixels=pixels,
                protected=protected,overlap=overlap,mp4_error=worst,
                evidence=local.tolist(),largest_steps=sorted(residual,key=lambda r:-r[1])[:6],
                pilot=rollbacks,master=info['master'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','scene','acting','opening','iris','kit'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--probe',type=Path)
    a=parser.parse_args()
    a.nex=a.nex.resolve()
    print(json.dumps(audit(a)))
