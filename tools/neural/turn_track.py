"""Independent screen motion for one calibrated studio turn. No angular inference.

Track the visible orbital patch, ear and hanging detail by a horizontal
search against frame zero. Never feed the observer's detections, geometry
maps or a desired endpoint into the search.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from review import read_image
from worker import require

# x, y, width, height and symmetric horizontal search extent at 448x512.
BOXES = dict(eye=(167,227,34,26,84),ear=(275,261,36,54,32),stud=(266,327,24,44,32))


def match(anchor,image,box):
    x,y,w,h,extent = box
    target = anchor[y:y+h,x:x+w]
    require(float(target.std())>=5,'flat reference')
    area = image[y:y+h,x-extent:x+w+extent]
    candidates = np.lib.stride_tricks.sliding_window_view(area,w,axis=1).transpose(1,0,3,2)
    scores = np.abs(candidates-target).mean(axis=(1,2,3))/255
    i = int(scores.argmin())
    require(0<i<len(scores)-1,'track outside search range')
    # Quadratic interpolation around the best pixel gives a subpixel
    # displacement. Report the raw winning patch error alongside it.
    a,b,c = scores[i-1:i+2]
    delta = .5*(a-c)/max(1e-12,a+c-2*b)
    return dict(dx=round(float(i-extent+delta),3),mae=round(float(b),6))


def measure(folder):
    receipt = json.loads((folder/'receipt.json').read_bytes())
    job = receipt['job']
    require((job['width'],job['height'],job['seed'])==(448,512,74)
            and job['frames']==len(receipt['frames'])>=3,'requires the seed-74 studio turn')
    frames = []
    for i,r in enumerate(receipt['frames']):
        rgb = read_image(folder,r,f'frame_{i:03d}.png').astype(float)
        require(rgb.shape==(512,448,3),'unexpected canvas')
        if not i:
            anchor = rgb
        frames.append({key:match(anchor,rgb,box) for key,box in BOXES.items()})
    summary = {}
    for name in BOXES:
        values = [f[name]['dx'] for f in frames]
        errors = [f[name]['mae'] for f in frames[1:]]
        summary[name] = dict(peak_step_px=round(float(abs(np.diff(values)).max()),3),
                             change_px=round(values[-1]-values[0],3),
                             mean_mae=round(sum(errors)/len(errors),6),last_mae=errors[-1])
    return dict(frames=frames,summary=summary)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    print(json.dumps(measure(p.parse_args().folder),indent=2))
