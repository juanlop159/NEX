"""Render the same archived Lumen MP4 on two workers and rebuild its score with NEX.

The input is a decoded H.264 movie. The master is lossless with respect to this
new pass, not a recovery of the uncompressed frames of the old production.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from creator_rgb import decode
from lumen_socket import Chart, HERE, Surface, control, digest, m, sources
from master import encode
from studio import takes


def render(nex,out):
    start=time.monotonic()
    source=HERE/'study/nai'
    receipt=m.manifest(source/'result.json')
    proof=receipt['identity']['lumen']
    origin=source/'final.mp4'
    assert proof['programs']==sources() and proof['actor']=='nai'
    assert digest(origin)==receipt['exports']['film.mp4']
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp=Path(folder)
        control_file=tmp/'result.json'
        shutil.copyfile(source/'control.json',control_file)
        assert digest(control_file)==proof['source']
        base,specs,rows,cue=control(nex,tmp)
        chart=Chart(nex,HERE/'fixture',base['identity'],specs,0)
        try:
            assert digest(chart.path)==proof['subject']
            shader=Surface(nex,tmp,chart,rows,proof['noise'])
            inputs=decode(origin,tmp)
            shots=takes.select(nex,rows,'giro')
            proof_frames=[]
            hashes=[]
            for k,row in enumerate(rows):
                name=f'frame_{k:03d}.png'
                file=tmp/name
                with Image.open(file) as pic:
                    frame=np.asarray(pic)
                original=inputs[str(k)][1]
                assert hashlib.sha256(frame.tobytes()).hexdigest()==original
                if row[0]==0:
                    frame,_=shader.frame(frame,row,k)
                    Image.fromarray(frame).save(file,compress_level=2)
                raw=hashlib.sha256(frame.tobytes()).hexdigest()
                assert (raw!=original)==(row[0]==0)
                hashes.append([original,raw])
                proof_frames.append(dict(sha256=digest(file)))
                if k in shots or k in (0,61,158,170,194):
                    shutil.copyfile(file,out/name)
        finally:
            chart.close()
        audio=m.sound(SimpleNamespace(out=out,nex=nex),cue)
        assert audio['stems']==receipt['audio']['stems']
        master,info=encode(out,tmp,proof_frames)
        subprocess.run(['ffmpeg','-v','error','-nostdin','-xerror','-n','-i',out/'master.mkv',
            '-map','0:v:0','-map','0:a:0','-c:v','libx264','-pix_fmt','yuv420p','-crf','14',
            '-preset','medium','-threads','3','-c:a','aac','-b:a','256k','-movflags','+faststart',
            out/'film.mp4'],check=True,timeout=180)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-xerror','-i',out/'film.mp4',
                    '-f','null','-'],check=True,timeout=90)
    result=dict(version='nex-lumen-replay/1',machine=platform.machine(),nex=digest(nex),
                origin=digest(origin),subject=proof['subject'],steps=0,frames=hashes,
                rows=base['identity']['rows'],stills=shots,stems=audio['stems'],
                files={f.name:digest(f) for f in out.iterdir()},master=info,
                seconds=time.monotonic()-start,rss_bytes=m.rss())
    assert result['files']['master.mkv']==master and len(hashes)==280
    m.publish(out/'replay.json',result)
    print(json.dumps(dict(frames=280,photos=len(shots),unet=0),separators=(',',':')))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    render(a.nex.resolve(),a.out.resolve())
