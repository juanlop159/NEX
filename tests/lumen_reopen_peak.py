"""Regression check on the frozen Mara/Eli test shot, using the ROI from blind review."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tools/lumen/measurements/opening'
PIN='1687048a1234b7de2d13bd699ed920f862aac6e2910223367e31f967e0b4b778'


def peak(rgb):
    roi=rgb[159:173,450:470]
    assert roi.shape==(14,20,3)
    return float((roi@[.2126,.7152,.0722]).max())


def png(path):
    with Image.open(path) as img:
        assert img.mode=='RGB' and img.size==(704,396)
        return peak(np.asarray(img))


def decoded(movie):
    cmd=['ffmpeg','-v','error','-i',str(movie),'-an','-vf',
         'trim=start_frame=228:end_frame=231,setpts=PTS-STARTPTS',
         '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-']
    data=subprocess.check_output(cmd,timeout=60)
    frames=np.frombuffer(data,dtype=np.uint8).reshape(3,396,704,3)
    return [peak(frame) for frame in frames]


def compare(name,before,after):
    # For this shot only. An isolated glint exceeds both adjacent samples.
    def spike(v): return v[1]-max(v[0],v[2])
    assert spike(before)>50 and spike(after)<=0,(before,after)
    print(json.dumps({name:dict(before=before,after=after)}))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--film',nargs=2,type=Path,metavar=('ACTUAR','RELEASE'))
    a=p.parse_args()
    if a.film:
        parent,child=a.film
        parent=parent/'final'
        assert hashlib.sha256((parent/'frame_229.png').read_bytes()).hexdigest()==PIN
        compare('png',*[[png(d/f'frame_{k}.png') for k in (228,229,230)] for d in [parent,child]])
        compare('mp4',decoded(parent/'film.mp4'),decoded(child/'film.mp4'))
    else:
        path=FIXTURES/'before-229.png'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
        before=[png(FIXTURES/f'before-{i}.png') for i in [228,229,230]]
        after=[before[0],png(FIXTURES/'after-229.png'),before[2]]
        compare('example',before,after)
