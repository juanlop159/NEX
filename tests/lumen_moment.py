"""Check a short preview against actual RGB, streamed delivery and stereo mix."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

from lumen_eyes import HERE,Image,control,digest,m
from moment import accent,plan


def test_selector(exe):
    rows=np.zeros((280,15))
    rows[5,1]=31
    rows[6,1]=31
    rows[7,1]=34
    rows[7,11]=.91
    rows[30,0]=1
    rows[30,1]=36
    rows[30,11]=1
    rows[179,1]=-32
    rows[179,11]=.05
    with tempfile.TemporaryDirectory() as t:
        for mode in ('run','interpret'):
            for label,n,expected in [('giro',20,(0,5,20)),('parpadeo',9,(3,7,12)),
                                     ('acento',12,(268,279,280)),('0',1,(0,0,1)),
                                     ('279',60,(220,279,280)),('175',9,(171,175,180))]:
                assert plan(exe,Path(t),rows,0,671999,label,n,mode)==expected
            for label,n in [('280',1),('15',0),('0',61)]:
                try:
                    plan(exe,Path(t),rows,0,0,label,n,mode)
                except subprocess.CalledProcessError:
                    pass
                else:
                    raise AssertionError('invalid request')
            for left,n,focus in [(0,15,6),(10,20,20),(259,21,269),(175,10,180)]:
                assert plan(exe,Path(t),rows,0,0,str(left),n,mode,paired=True)==(left,focus,left+n)
            for left,n in [(3,9),(22,18),(5,8),(261,20)]:
                try:
                    plan(exe,Path(t),rows,0,0,str(left),n,mode,paired=True)
                except subprocess.CalledProcessError:
                    continue
                raise AssertionError('accepted closed plateau, cut or invalid paired interval')
            cut=np.zeros_like(rows)
            cut[50:110,0]=1
            for target in (50,109):
                cut[:,1]=0
                cut[target,1]=-30
                assert plan(exe,Path(t),cut,1,0,'perfil',1,mode)==(target,target,target+1)
                assert plan(exe,Path(t),cut,1,0,'perfil',60,mode)==(50,target,110)
            cut[50,0]=0
            try:
                plan(exe,Path(t),cut,1,0,'perfil',60,mode)
            except subprocess.CalledProcessError:
                pass
            else:
                raise AssertionError('profile crossed the cut')
    print('PASS selection, tie, cut, blink, first and last audio sample')


def rgb(path):
    with Image.open(path) as im:
        assert im.size==(704,396) and im.mode=='RGB'
        return im.tobytes()


def audit(exe,folder,turn,ctrl,label,n):
    doc=m.manifest(folder/'receipt.json')
    full=m.manifest(turn/'result.json')
    assert doc['version']=='nex-moment/1' and doc['unet']==0
    a=doc['method']
    b=full['identity']['continuity']
    assert a['nex']==digest(exe) and a['control']==digest(ctrl/'result.json')
    assert a['parent']==doc['source']==b['parent']
    if label in ('perfil','lateral') or 'points' in a.get('fixation',{}):
        if label=='perfil':
            assert a['profile']==b['profile']
        if label=='lateral' and 'lateral' in b:
            level=b['lateral']
            pair=full['identity']['take']['job']['pair']
            default=pair.index(full['identity']['lumen']['actor'])
            role=str(a.get('performer',{'role':default})['role'])
            assert a['lateral']==dict(level=level['level'],plates={role:level['plates'][role]})
        else:
            assert 'lateral' not in a and 'lateral' not in b
        if 'response' in b:
            if 'performer' not in a:
                # The short demo defaults to the graded role. The full
                # dialogue names both roles explicitly, including the lead.
                original=full['identity']['lumen']
                assert all(b['performer'][k]==original[k] for k in ('actor','subject'))
                b={k:v for k,v in b.items() if k!='performer'}
            elif a['performer']['role']!=b['performer']['role']:
                b=dict(b,**b['response'])
    assert a['programs']==b['programs']
    assert set(doc['programs'])=={'muestra','moment.py','moment.nex','listen.py','listen.nex'}
    assert all(a.get(k,False)==b.get(k,False) for k in
               ('skin','cornea','wet','fixation','input','control','profile','lids_only','pestanas','performer'))
    for name,sha in doc['programs'].items():
        assert (HERE/name if name!='muestra' else HERE.parents[1]/name).is_file()
        assert digest(HERE/name if name!='muestra' else HERE.parents[1]/name)==sha
    score,_,rows,cue=control(exe,ctrl)
    ident=full['identity']
    pair=ident['take']['job']['pair']
    actor=b.get('performer',ident['lumen'])['actor']
    role=pair.index(actor)
    if 'performer' in b:
        assert b['performer']['role']==role
    slots=[k for k in range(280) if rows[k,0]==role]
    if label=='parpadeo':
        focus=max(slots,key=lambda k:rows[k,11])
    elif label in ('giro','perfil','lateral'):
        focus=max((k for k in slots if rows[k,11]<=.04),key=lambda k:abs(rows[k,1]))
    elif label=='acento':
        focus=cue['accent']
        assert full['audio']['accent_sample']==focus*2400
        for bad in (focus*2400+1, float(focus*2400)):
            try:
                accent(exe,score['identity'],{'audio':{'accent_sample':bad}})
            except ValueError as exc:
                assert 'changed score accent' in str(exc)
            else:
                raise AssertionError('accepted altered score')
    else:
        focus=int(label)
    first=max(0,min(focus-n//2,280-n))
    if label in ('perfil','lateral'):
        lo=hi=focus
        while lo and rows[lo-1,0]==role:
            lo-=1
        while hi+1<280 and rows[hi+1,0]==role:
            hi+=1
        assert hi-lo+1>=n
        first=max(lo,min(first,hi+1-n))
    assert (first,focus,first+n)==(doc['first'],doc['focus'],doc['stop'])
    assert set(doc['files'])=={'focus.png','clip.mp4','mix.wav'}
    assert all(digest(folder/name)==sha for name,sha in doc['files'].items())
    assert len(doc['rgb'])==n
    frames=[]
    for k in range(first,first+n):
        path=turn/f'frame_{k:03d}.png'
        assert digest(path)==full['frames'][k]['sha256']
        x=rgb(path)
        assert hashlib.sha256(x).hexdigest()==doc['rgb'][str(k)],k
        if k==focus:
            assert rgb(folder/'focus.png')==x
        frames.append(x)
    # Compare the decoded images against encoding the matching window of
    # the full job independently via rawvideo. Its long GOP has different
    # neighbours and cannot be used as a reference for a new encode.
    ff=['ffmpeg','-nostdin','-v','error','-xerror']
    with tempfile.TemporaryDirectory() as t:
        movie=Path(t)/'control.mp4'
        subprocess.run([*ff,'-f','rawvideo','-pix_fmt','rgb24','-video_size','704x396',
                        '-framerate','20','-i','pipe:0','-an','-c:v','libx264','-threads','3',
                        '-crf','14','-pix_fmt','yuv420p',movie],input=b''.join(frames),check=True,timeout=60)
        def decode(source):
            return subprocess.check_output([*ff,'-i',source,'-map','0:v:0','-fps_mode','passthrough',
                        '-pix_fmt','+yuv420p','-f','framehash','-hash','sha256','pipe:1'],timeout=60)
        assert decode(movie)==decode(folder/'clip.mp4')
    wav=turn/'resonance.wav'
    assert digest(wav)==full['audio']['stems']['resonance']
    with wave.open(str(wav),'rb') as src,wave.open(str(folder/'mix.wav'),'rb') as dst:
        src.setpos(first*2400)
        assert dst.getparams()[:4]==(2,2,48000,n*2400)
        pcm=src.readframes(n*2400)
        assert dst.readframes(n*2400)==pcm
    mix=subprocess.check_output([*ff,'-i',folder/'clip.mp4','-map','0:a:0','-f','s16le','pipe:1'],timeout=30)
    assert mix==pcm
    print(json.dumps(dict(focus=focus,first=first,stop=first+n,rgb=n,video=n,pcm=len(mix)//4,
                          inputs=len(doc['inputs']),unet=0),separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',nargs=4,metavar=('SAMPLE','TURN','CONTROL','MOMENT'))
    p.add_argument('--frames',type=int,default=20)
    args=p.parse_args()
    if args.job:
        audit(args.nex.resolve(),*map(Path,args.job[:3]),args.job[3],args.frames)
    else:
        test_selector(args.nex.resolve())
