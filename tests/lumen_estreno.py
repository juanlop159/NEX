"""Audit a delivered Estreno kit against an actual take, performance and optional reopening."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
STEMS={'accent','air','music','resonance'}


def sha(path):
    assert path.is_file() and not path.is_symlink(),path
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    assert path.is_file() and not path.is_symlink(),path
    return json.loads(path.read_bytes())


def rgb(path):
    with Image.open(path,formats=['PNG']) as im:
        assert im.mode=='RGB' and im.size==(704,396),path
        return im.tobytes()


def movie(path):
    # Count decoded pictures and check each presentation time. AAC may end
    # with a partial block padded by the decoder.
    fields=('stream=codec_name,width,height,avg_frame_rate,time_base,start_time,duration,'
            'sample_rate,channels:frame=stream_index,pts,nb_samples')
    probe=subprocess.run(['ffprobe','-v','error','-protocol_whitelist','file','-f','mov',
                          '-i',path,'-show_frames','-show_streams','-show_entries',fields,
                          '-of','json'],capture_output=True,check=True,timeout=60)
    assert not probe.stderr,probe.stderr
    data=json.loads(probe.stdout)
    v,a=data['streams']
    assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'])==('h264',704,396,'20/1')
    assert (a['codec_name'],a['sample_rate'],a['channels'])==('aac','48000',2)
    assert all(Fraction(s['start_time'])==0 and Fraction(s['duration'])==14 for s in (v,a))
    vt,at=Fraction(v['time_base']),Fraction(a['time_base'])
    frames=samples=0
    for row in data['frames']:
        if row['stream_index']==0:
            assert row['pts']*vt*20==frames,frames
            frames+=1
        else:
            assert row['stream_index']==1 and row['pts']*at*48000==samples,samples
            samples+=row['nb_samples']
    assert frames==280 and 672000<=samples<672000+1024,(frames,samples)


def audit(args):
    kit=args.kit
    base,night,show=args.scene/'scene/control',args.scene/'turn',args.actuar/'final'
    final=args.apertura or show
    info=read(kit/'manifest.json')
    assert info['version']=='nex-premiere/1'
    assert info['receipt']==sha(final/'result.json')
    paths=dict(control=base,night=night,performance=show)
    for name,folder in paths.items():
        assert info[name]==sha(folder/'result.json'),name
    source,take,performance=[read(p/'result.json') for p in (base,night,show)]
    h=source['identity']
    t=take['identity']
    actor=performance['identity']
    assert t['take']==h['take'] and t['continuity']['version']=='nex-night/1'
    assert t['continuity']['control']==t['lumen']['source']==info['control']
    assert actor['version']=='nex-ensemble/1' and actor['original']==info['control']
    assert actor['compiler']==h['nex'] and performance['audit']['unet']==0
    if not actor['directed']:
        assert actor['eyes']==info['night']
    latest=performance
    records=[source,take,performance]
    if args.apertura:
        latest=read(final/'result.json')
        link=latest['identity']
        assert link['version']=='nex-reopen/1' and latest['unet']==0 and actor['directed']
        assert link['compiler']==h['nex'] and link['programs']['actuar']==actor['script']
        assert all(link[key]==info[key] for key in paths)
        records.append(latest)

    accent=source['audio']['accent_sample']
    stems=source['audio']['stems']
    assert set(stems)==STEMS and type(accent) is int and 0<=accent<672000 and accent%2400==0
    for key,value in dict(frames=280,fps=20,sample_rate=48000,accent_sample=accent,unet=0).items():
        assert type(info[key]) is int and info[key]==value,key
    for doc in records:
        assert doc['audio']['stems']==stems and doc['audio']['accent_sample']==accent
        assert len(doc['frames'])==280
        for k,f in enumerate(doc['frames']):
            ref=source['frames'][k]
            assert type(f['tick']) is int and f['tick']==k,k
            assert (f['role'],f['yaw'])==(ref['role'],ref['yaw']),k

    photos=info['photos']
    ticks=[p['tick'] for p in photos]
    assert ticks and len(set(ticks))==len(ticks)
    assert all(type(k) is int and 0<=k<280 for k in ticks)
    if args.frames is None:
        cuts=[0,*h['take']['job']['cuts'],280]
        assert len(cuts)==5 and len(ticks)==4
        assert all(lo<=k<hi for k,lo,hi in zip(ticks,cuts,cuts[1:])),(ticks,cuts)
    else:
        assert re.fullmatch(r'[0-9]{1,3}(,[0-9]{1,3})*',args.frames)
        assert ticks==list(map(int,args.frames.split(','))),ticks
    assert photos==[dict(tick=k,file=f'frame_{k:03d}.png',ms=k*50,sample=k*2400) for k in ticks]

    expected={'film.mp4':latest['exports']['film.mp4']}
    expected.update({s+'.wav':stems[s] for s in STEMS})
    for k in ticks:
        expected[f'frame_{k:03d}.png']=latest['frames'][k]['sha256']
    assert ('master' in info)==args.master
    if args.master:
        expected['master.mkv']=latest['master']['sha256']
    assert info['sha256']==expected
    assert {p.name for p in kit.iterdir()}==set(expected)|{'manifest.json'}
    for name,digest in expected.items():
        assert sha(kit/name)==sha(final/name)==digest,name
        assert not (kit/name).samefile(final/name),name

    movie(kit/'film.mp4')
    for s in STEMS:
        name=s+'.wav'
        assert sha(base/name)==stems[s],name
        with wave.open(str(kit/name),'rb') as w:
            assert w.getparams()[:5]==(2,2,48000,672000,'NONE'),name
            assert len(w.readframes(672000))==2688000,name
    # A change of PNG compression alone is not a visible edit.
    changed=[]
    for k in ticks:
        name=f'frame_{k:03d}.png'
        assert sha(night/name)==take['frames'][k]['sha256'],name
        if rgb(kit/name)!=rgb(night/name):
            changed.append(k)
    if args.frames is None:
        assert changed,'all default stills match the original night take'

    proof={}
    if args.master:
        sys.path.insert(0,str(ROOT/'tools/lumen'))
        from master import verify
        proof=verify(kit/'master.mkv',final,latest['frames'],kit/'resonance.wav')
        assert proof==info['master']
        assert latest['master']==dict(proof,sha256=expected['master.mkv'])
    return dict(frames=280,photos=ticks,changed_photos=len(changed),changed_ticks=changed,
                audio_tracks=4,accent_sample=accent,movie=expected['film.mp4'],unet=0,**proof)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('scene',type=Path,metavar='SET')
    parser.add_argument('actuar',type=Path,metavar='ACTUAR')
    parser.add_argument('kit',type=Path,metavar='KIT')
    parser.add_argument('--apertura',type=Path,metavar='PARPADEO')
    parser.add_argument('--frames',help='explicit frame numbers, in delivery order')
    parser.add_argument('--master',action='store_true')
    print(json.dumps(audit(parser.parse_args()),separators=(',',':')))
