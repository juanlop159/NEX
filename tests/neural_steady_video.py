"""Read the two final MP4s through FFmpeg. Measure every frame, including blinks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from depth_review import landmarks,patches
from flow import sample
from parallax import relief
from render import digest
from steady import image


def frames(movie,count,fps):
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(movie)])
    track = json.loads(probe)['streams'][0]
    assert (track['width'],track['height'],track['r_frame_rate'],int(track['nb_frames']))==(448,448,f'{fps}/1',count)
    raw = subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(movie),'-an',
                                   '-f','rawvideo','-pix_fmt','rgb24','-'])
    return np.frombuffer(raw,dtype='uint8').reshape(count,448,448,3)


def measure(take,movies):
    doc = json.loads((take/'receipt.json').read_bytes())
    x,y = patches(landmarks(take/'clean.jsonl')[0])
    top = doc['crop'][1]
    points,masks = [],[]
    for r in doc['frames']:
        u,v,_,_ = relief(x+32,y+top,r['plan'],doc['job'])
        uv = u-32.5,v-top-.5
        assert min(a.min() for a in uv)>=0 and max(a.max() for a in uv)<=447
        points.append(uv)
        masks.append(sample(image(take/'opacity'/r['file'],'L'),*uv)==0)
    mask = np.stack(masks)
    visible = mask[:-2]&mask[1:-1]&mask[2:]
    assert visible.any()
    result = dict(frame_count=len(points),visible_samples=int(visible.sum()),samples=int(visible.size),
                  receipt=digest(take/'receipt.json'))
    for tag,movie in zip(('original','processed'),movies):
        frameset = frames(movie,len(points),doc['job']['fps'])
        z = np.stack([sample(frame,*uv) for frame,uv in zip(frameset,points)])
        d = np.abs(np.diff(z,n=2,axis=0)).mean(axis=-1)
        width = round(z.shape[2]**.5)
        crop = z.reshape(len(points),4,width,width,3)
        grad = .5*sum(np.abs(np.diff(crop,axis=axis)).mean() for axis in (2,3))
        result[tag] = dict(sha256=digest(movie),second_difference=float(d.mean()),
                           visible=float(d[visible].mean()),gradient=float(grad))
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('take',type=Path)
    p.add_argument('movies',type=Path,nargs=2)
    a = p.parse_args()
    print(json.dumps(measure(a.take,a.movies),indent=2))
