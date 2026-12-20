"""Compare eye registration against full night controls and frozen neural assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
PROGRAM=ROOT/'tools/lumen/registration.nex'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contracts(nex,tmp):
    # A known chromatic support, a dark lateral stripe and a neutral second eye.
    rgb=np.full((512,512,3),100,np.uint8)
    rgb[95:106,96:112,2]=125
    rgb[95:106,86:90]=10
    Image.fromarray(rgb).save(tmp/'subject.png')
    eyes=[[x,100,20,7,0] for x in (100,200)]
    prior=[[x-4,102,10] for x in (100,200)]
    def call(mode,pair,ok):
        (tmp/'pair.json').write_text(json.dumps(pair))
        proc=subprocess.run([nex,mode,PROGRAM],cwd=tmp,capture_output=True,timeout=30)
        assert (proc.returncode==0)==ok
        return proc.stdout
    emitted=[]
    for mode in ('run','interpret'):
        data=call(mode,[eyes,prior],True)
        emitted.append(data)
        measured=np.array([np.fromstring(row[1:-1],sep=' ') for row in data.splitlines()])
        assert np.allclose(measured,[[104,100.56,9.44,5],[196,102,10,0]],atol=1e-9,rtol=0)
        for bad in [[],[eyes,[]],[eyes,[[65,100,10],prior[1]]],[eyes,[[100,100,16],prior[1]]]]:
            call(mode,bad,False)
    assert emitted[0]==emitted[1]
    def reject(reason,*args):
        out=tmp/'new'
        p=subprocess.run([sys.executable,ROOT/'nocturno','--nex',nex,tmp/'input',
                          '--weights',tmp/'models','-o',out,*args],capture_output=True,timeout=30)
        assert p.returncode and not out.exists() and reason in p.stderr and b'Traceback' not in p.stderr,p
    (tmp/'models').mkdir()
    (tmp/'input').mkdir()
    (tmp/'input/result.json').write_text('{"version":"nex-portrait/1"}')
    reject(b'expected 38 steps','--cpu','0')
    reject(b'expected 38 steps','--cpu','20')
    reject(b'brief English location','--cpu','38','--place','a&b')
    reject(b'missing or linked asset file','--cpu','38')
    return dict(engines=2,invalid_per_engine=4,cli_rejected=4)


def verify(nex,path):
    sys.path.insert(0,str(ROOT/'tools/casting'))
    from fit import fit
    from nocturne_take import anchors
    from types import SimpleNamespace
    info=read(path/'result.json')
    assets=path/'assets'
    doc=read(path/'production.json')
    assert info['version']=='nex-night/1' and info['programs']['nex']==sha(nex)
    assert info['production']==sha(path/'production.json') and info['cue']==sha(path/'cue.json')
    assert len(info['stages'])==3 and info['unet']==sum(s['unet'] for s in info['stages'] if not s['cached'])
    for stage,(name,stem,steps) in zip(info['stages'],[('actor','subject',20),('pose','closed',18),
                                                      ('scene','scene',20)],strict=True):
        folder=assets/name
        assert stage['stage']==name and stage['receipt']==sha(folder/(name+'.json'))
        assert stage['unet']==steps and stage['image']==sha(folder/(stem+'.png'))
        assert sha(folder/(stem+'.f32'))==read(folder/(name+'.json'))['sha256']
    assert info['parent']==sha(assets/'actor/actor.json')==read(assets/'actor/result.json')['receipt']
    job=read(assets/'actor/actor.json')['job']
    raw=fit(nex,assets/'actor/subject.png',job,job['prompt'])
    assert doc['fit']['rig']==raw['rig']
    links=SimpleNamespace(nex=nex,actor=assets/'actor',pose=assets/'pose',scene=assets/'scene')
    anchors(links,doc['fit']['rig'],doc['fit']['style'])
    assert read(assets/'scene/scene.json')['spec']==doc['scene']
    assert read(assets/'pose/pose.json')['job']==doc['pose']
    assert len(info['frames'])==160 and info['timing']['fps']==20
    assert sorted(info['exports'])==['film.avi','film.mp4']
    for name,digest in info['exports'].items():
        assert sha(path/name)==digest
    for stem in ('air','music','accent','resonance'):
        file=path/(stem+'.wav')
        assert sha(file)==info['audio']['stems'][stem]
        with wave.open(str(file)) as stream:
            assert stream.getparams()[:4]==(2,2,48000,384000)
            assert len(stream.readframes(384000))==384000*4
    video,sound=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                        '-of','json',path/'film.mp4'],timeout=45))['streams']
    assert [video[k] for k in ('codec_name','width','height','avg_frame_rate','nb_frames')]==[
        'h264',512,512,'20/1','160']
    assert (sound['codec_name'],sound['channels'],sound['sample_rate'])==('aac',2,'48000')
    assert all(float(s['duration'])==8 and float(s['start_time'])==0 for s in (video,sound))
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',path/'film.mp4',
                    '-map','0:v','-map','0:a','-f','null','-'],check=True,timeout=90)
    for k,record in enumerate(info['frames']):
        assert k==record['tick'] and record['sha256']==sha(path/f'frame_{k:03d}.png')
    return info


def comparison(nex,reference,trial):
    base,edit=[verify(nex,p) for p in (reference,trial)]
    assert edit['unet']==0 and edit['stages'][0]['cached']
    assert edit['programs']['registration']==sha(PROGRAM) and edit['programs']['launcher']==sha(ROOT/'nocturno')
    assert all(base[key]==edit[key] for key in ('parent','cue','seed','timing','side','place','rain'))
    # seconds is synthesizer runtime. Compare the complete PCM sources and muxed AAC.
    assert base['audio']['seconds']>0 and edit['audio']['seconds']>0
    assert set(base['audio'])==set(edit['audio'])=={'seconds','lufs','accent_sample','stems'}
    assert all(base['audio'][k]==edit['audio'][k] for k in ('lufs','accent_sample','stems'))
    def aac(path):
        return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',path/'film.mp4',
                                        '-map','0:a','-c','copy','-f','adts','-'],timeout=30)
    assert aac(reference)==aac(trial)!=b''
    assert [s['receipt'] for s in base['stages']]==[s['receipt'] for s in edit['stages']]
    assert base.get('alignment') is None
    fitted=read(reference/'production.json')['fit']
    centers=np.asarray([e[:2] for e in fitted['rig']['eyes']])
    spacing=centers[1,0]-centers[0,0]
    changed=total=0
    closed=[]
    yaw=[]
    for i,(a,b) in enumerate(zip(base['frames'],edit['frames'],strict=True)):
        assert a['signal']==b['signal'] and a['controls']==b['controls']
        yaw.append(a['signal'][4])
        if a['controls'][8]>=.86:
            closed.append(i)
            assert a['sha256']==b['sha256']
        if a['sha256']==b['sha256']:
            continue
        name=f'frame_{i:03d}.png'
        before,after=[np.asarray(Image.open(p/name)) for p in (reference,trial)]
        y,x=np.nonzero((before!=after).any(-1))
        assert x.size
        assert np.all(np.min(np.hypot(x[:,None]-centers[:,0],y[:,None]-centers[:,1]),axis=1)<.6*spacing)
        total+=len(x)
        changed+=1
    align=edit['alignment']
    assert {54,79,132}<=set(closed)
    if align and align['applied']:
        assert align['original']==fitted['style']['eyes'] and changed>0
        assert all(row[3]>=4 for row in align['measurements'])
    else:
        assert changed==0
    return dict(parent=base['parent'],pose=base['stages'][1]['receipt'],scene=base['stages'][2]['receipt'],
                yaw=[min(yaw),max(yaw)],changed=changed,pixels=total,protected=closed,
                seconds=8,frames=160,samples=384000,unet=[base['unet'],edit['unet']],alignment=align)


def chain(nex,first,second):
    before,after=[verify(nex,p) for p in (first,second)]
    assert before['unet']==38 and after['unet']==20
    assert before['parent']==after['parent'] and before['place']!=after['place']
    assert [s['cached'] for s in before['stages']]==[True,False,False]
    assert [s['cached'] for s in after['stages']]==[True,True,False]
    keys=[s['receipt'] for s in after['stages']]
    assert keys[:2]==[s['receipt'] for s in before['stages'][:2]]
    assert keys[2]!=before['stages'][2]['receipt']
    assert before['exports']['film.mp4']!=after['exports']['film.mp4']
    assert [r['controls'] for r in before['frames']]==[r['controls'] for r in after['frames']]
    return dict(parent=after['parent'],pose=keys[1],cost=[38,20],places=[before['place'],after['place']],
                frames=320,samples=768000)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--compare',type=Path,nargs=2,metavar=('CONTROL','REPLAY'),action='append')
    p.add_argument('--chain',type=Path,nargs=2,metavar=('FIRST','SECOND'))
    a=p.parse_args()
    nex=a.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        summary=contracts(nex,Path(tmp))
    if a.chain:
        summary['chain']=chain(nex,*a.chain)
    if a.compare:
        films=[comparison(nex,*pair) for pair in a.compare]
        assert len({f['parent'] for f in films})==len({f['pose'] for f in films})==1
        if a.chain:
            assert films[0]['parent']==summary['chain']['parent'] and films[0]['pose']==summary['chain']['pose']
        summary.update(pairs=films,scenes=len({f['scene'] for f in films}))
    print(json.dumps(summary))
