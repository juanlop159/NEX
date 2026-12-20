"""Test wide mux with genuine directed AAC, or check an exported shot against its PNGs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/acting'))
from wide_export import export,verify


def adts(path):
    return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-protocol_whitelist',
        'file','-f','mov','-i',path,'-map','0:a:0','-c:a','copy','-f','adts','-'],timeout=60)


def audit(folder,source,n):
    checked=verify(folder,source,n)
    audio=adts(source)
    assert audio and adts(folder/'film.mp4')==audio
    assert checked['frames']==n and checked['samples']==n*2400
    assert 0<=checked['last_frame_mae']<=checked['max_frame_mae']<5
    assert checked['mp4']==hashlib.sha256((folder/'film.mp4').read_bytes()).hexdigest()
    return checked


def exercise(folder,source,n):
    folder.mkdir()
    # Numerical diagnostic with a changing horizontal coordinate and a final pulse.
    for k in range(n):
        im=Image.new('RGB',(896,504),(44,72,96) if k<n-1 else (238,232,240))
        im.paste((180,82,52),(3*k,0,3*k+32,504))
        im.save(folder/f'frame_{k:03d}.png')
    result=export(folder,source,n)
    assert result==audit(folder,source,n)
    refusals=[]

    def reject(reason,fn,*args):
        try:
            fn(*args)
        except ValueError as exc:
            assert str(exc).startswith(reason),str(exc)
            refusals.append(reason)
        else:
            raise AssertionError('accepted '+reason)

    reject('wide movie already exists',export,folder,source,n)
    reject('expected 160 or 280 frames',verify,folder,source,n-1)
    target=folder/'film.mp4'
    bad=folder/'invalid'
    bad.mkdir()
    os.link(target,bad/'film.mp4')
    for k in range(n-1):
        name=f'frame_{k:03d}.png'
        os.link(folder/name,bad/name)
    reject('invalid frame sequence',verify,bad,source,n)
    os.link(folder/'frame_000.png',bad/f'frame_{n-1:03d}.png')
    reject(f'decoded frame {n-1} MAE',verify,bad,source,n)
    for case in ('shift','silence'):
        dest=folder/case
        dest.mkdir()
        for path in folder.glob('frame_*.png'):
            os.link(path,dest/path.name)
        args=['ffmpeg','-v','error','-nostdin','-n','-xerror','-i',target]
        if case=='shift':
            args+=['-itsoffset','0.125','-i',target,'-map','0:v:0','-map','1:a:0','-c','copy']
        else:
            args+=['-c:v','copy','-af',f'atrim=end_sample={n*2400},volume=0','-c:a','aac','-threads','1']
        movie=dest/'film.mp4'
        subprocess.run([*args,movie],check=True,timeout=60)
        if case=='shift':
            # A clock error must fail even though every AAC payload is unchanged.
            assert adts(movie)==adts(source)
            reject('wrong audio format or clock',verify,dest,source,n)
        else:
            assert adts(movie)!=adts(source)
            reject('different AAC or timing',verify,dest,source,n)
    return dict(checked=result,refusals=refusals)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='original directed film.mp4')
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--work',type=Path,help='new directory for diagnostics')
    group.add_argument('--film',type=Path,help='wide movie directory')
    args=parser.parse_args()
    n=int(subprocess.check_output(['ffprobe','-v','error','-protocol_whitelist','file','-f','mov',
           '-i',args.source,'-select_streams','v:0','-show_entries','stream=nb_frames',
           '-of','csv=p=0'],timeout=30))
    assert n in (160,280)
    checked=exercise(args.work,args.source,n) if args.work else audit(args.film,args.source,n)
    print(json.dumps(checked,separators=(',',':')))
